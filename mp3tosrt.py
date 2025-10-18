from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import requests
import torch
import whisper

DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"


@dataclass
class SubtitleSegment:
    index: int
    start: float
    end: float
    text: str


def load_model(model_name: str = "medium") -> whisper.Whisper:
    """Load a Whisper model on the best available device."""
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    return whisper.load_model(model_name, device=device)


def prompt_audio_path() -> Path:
    """Ask the user for an audio filename and validate its existence."""
    raw_input = input("请输入要转换的音频文件名（含扩展名，默认查找当前目录）: ").strip()
    if not raw_input:
        raise ValueError("未提供文件名。")

    candidate = Path(raw_input)
    if candidate.exists():
        return candidate

    # Try appending .mp3 if user omitted extension
    if not candidate.suffix:
        mp3_candidate = candidate.with_suffix(".mp3")
        if mp3_candidate.exists():
            return mp3_candidate

    raise FileNotFoundError(f"未找到音频文件：{candidate}")


def transcribe_segments(
    model: whisper.Whisper,
    audio_path: Path,
    *,
    task: str,
    language: Optional[str] = None,
) -> List[SubtitleSegment]:
    """Run Whisper and convert the result into SubtitleSegment objects."""
    options = {
        "task": task,
        "verbose": False,
    }
    if language:
        options["language"] = language
    # Avoid half-precision on non-CUDA devices to prevent NaNs.
    try:
        device_name = str(model.device)
    except AttributeError:
        device_name = "cpu"
    if device_name != "cuda":
        options["fp16"] = False

    result = model.transcribe(str(audio_path), **options)
    segments = result.get("segments", [])
    return [
        SubtitleSegment(
            index=i + 1,
            start=float(segment["start"]),
            end=float(segment["end"]),
            text=segment["text"].strip(),
        )
        for i, segment in enumerate(segments)
    ]


def format_timestamp(seconds: float) -> str:
    milliseconds = int(round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1_000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def render_srt(segments: Iterable[SubtitleSegment]) -> str:
    blocks = []
    for segment in segments:
        start = format_timestamp(segment.start)
        end = format_timestamp(segment.end)
        blocks.append(f"{segment.index}\n{start} --> {end}\n{segment.text}\n")
    return "\n".join(blocks).strip() + "\n"


def require_deepseek_api_key() -> str:
    """Fetch DeepSeek API key from environment variables."""
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError(
            "未设置 DeepSeek API Key，请在环境变量 DEEPSEEK_API_KEY 中配置密钥。"
        )
    return key


def _strip_code_fence(content: str) -> str:
    """Remove optional Markdown code fences from LLM output."""
    content = content.strip()
    if content.startswith("```"):
        parts = content.split("```", 2)
        if len(parts) >= 2:
            content = parts[1]
    return content.strip()


def _extract_json_array_from_text(text: str) -> List[str]:
    """Try to extract and parse the first JSON array embedded in text."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("DeepSeek 返回内容为空。")

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass

    start = stripped.find("[")
    end = stripped.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("未在 DeepSeek 返回内容中找到 JSON 数组。")

    candidate = stripped[start : end + 1]
    return json.loads(candidate)


def _parse_translation_payload(payload: str, expected: int) -> List[str]:
    """Parse DeepSeek JSON response and ensure count matches."""
    parsed = _extract_json_array_from_text(payload)
    if len(parsed) != expected:
        raise ValueError("DeepSeek 返回的翻译结果数量与请求数量不一致。")
    return [str(item).strip() for item in parsed]


def translate_texts(texts: List[str], *, batch_size: int = 8) -> List[str]:
    """Translate English strings into simplified Chinese via DeepSeek API."""
    api_key = require_deepseek_api_key()
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    )

    translated: List[str] = []
    for start in range(0, len(texts), batch_size):
        batch = [text or "" for text in texts[start : start + batch_size]]
        numbered = "\n".join(f"{idx + 1}. {line}" for idx, line in enumerate(batch))
        prompt = (
            "请把以下英文字幕逐条翻译成简体中文，保留原意与礼貌语气。"
            "输出 JSON 数组，每个元素对应一条字幕的中文翻译。只输出 JSON。"
        )
        body = {
            "model": "deepseek-chat",
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "You are a precise subtitle translator."},
                {"role": "user", "content": f"{prompt}\n\n{numbered}"},
            ],
        }
        try:
            content = ""
            response = session.post(DEEPSEEK_API_URL, json=body, timeout=60)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            cleaned = _strip_code_fence(content)
            translated_batch = _parse_translation_payload(cleaned, len(batch))
            translated.extend(translated_batch)
        except requests.RequestException as exc:
            raise RuntimeError(f"调用 DeepSeek 翻译接口失败：{exc}") from exc
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            snippet = content.strip()[:200] if content else ""
            raise RuntimeError(
                f"解析 DeepSeek 翻译结果失败：{exc}。返回内容片段：{snippet!r}"
            ) from exc
    return translated


def replace_texts(
    segments: Iterable[SubtitleSegment], new_texts: List[str]
) -> List[SubtitleSegment]:
    """Return new SubtitleSegments with the same timing but different text."""
    original_segments = list(segments)
    if len(original_segments) != len(new_texts):
        raise ValueError(
            "字幕段落数与翻译结果数量不一致，无法生成中文字幕。"
        )

    updated_segments = []
    for segment, text in zip(original_segments, new_texts):
        updated_segments.append(
            SubtitleSegment(
                index=segment.index,
                start=segment.start,
                end=segment.end,
                text=text,
            )
        )
    return updated_segments


def main() -> None:
    try:
        audio_path = prompt_audio_path()
    except (ValueError, FileNotFoundError) as exc:
        print(exc)
        return

    model = load_model("medium")

    print("正在使用 Whisper 生成英文字幕（translate 模式，自动检测语种）...")
    english_segments = transcribe_segments(
        model,
        audio_path,
        task="translate",
        language=None,
    )
    english_srt = render_srt(english_segments)
    english_path = audio_path.with_name(f"{audio_path.stem}_en.srt")
    english_path.write_text(english_srt, encoding="utf-8")
    print(f"英文字幕已保存至 {english_path}")

    print("正在将英文字幕翻译成中文字幕...")
    chinese_texts = translate_texts([segment.text for segment in english_segments])
    chinese_segments = replace_texts(english_segments, chinese_texts)
    chinese_srt = render_srt(chinese_segments)
    chinese_path = audio_path.with_name(f"{audio_path.stem}_zh.srt")
    chinese_path.write_text(chinese_srt, encoding="utf-8")
    print(f"中文字幕已保存至 {chinese_path}")


if __name__ == "__main__":
    main()
