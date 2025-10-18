from __future__ import annotations

import subprocess
from pathlib import Path

import mp3tosrt


def prompt_video_path() -> Path:
    """Prompt the user for an MP4 filename and validate it exists."""
    raw_input = input("请输入要转换的 MP4 文件名（含扩展名，默认查找当前目录）: ").strip()
    if not raw_input:
        raise ValueError("未提供文件名。")

    candidate = Path(raw_input)
    if candidate.exists():
        return candidate

    if not candidate.suffix:
        mp4_candidate = candidate.with_suffix(".mp4")
        if mp4_candidate.exists():
            return mp4_candidate

    raise FileNotFoundError(f"未找到视频文件：{candidate}")


def extract_audio_to_mp3(video_path: Path, *, overwrite: bool = True) -> Path:
    """Use ffmpeg to extract the audio track as MP3."""
    audio_path = video_path.with_suffix(".mp3")
    if audio_path.exists() and not overwrite:
        return audio_path

    command = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "mp3",
        str(audio_path),
    ]
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr or ""
        raise RuntimeError(
            f"提取音频失败：ffmpeg 返回错误（退出码 {exc.returncode}）。\n{stderr}"
        ) from exc
    except FileNotFoundError as exc:
        raise RuntimeError("未找到 ffmpeg，请先安装或将其加入 PATH。") from exc

    return audio_path


def build_srt_paths(video_path: Path) -> tuple[Path, Path]:
    """Return (english_srt_path, chinese_srt_path) for the given video."""
    english_path = video_path.with_name(f"{video_path.stem}_en.srt")
    chinese_path = video_path.with_name(f"{video_path.stem}_zh.srt")
    return english_path, chinese_path


def generate_subtitles_for_audio(audio_path: Path, english_path: Path, chinese_path: Path) -> None:
    """Reuse mp3tosrt pipeline to create English and Chinese subtitles."""
    model = mp3tosrt.load_model("medium")

    print("正在使用 Whisper 生成英文字幕（translate 模式，自动检测语种）...")
    english_segments = mp3tosrt.transcribe_segments(
        model,
        audio_path,
        task="translate",
        language=None,
    )
    english_srt = mp3tosrt.render_srt(english_segments)
    english_path.write_text(english_srt, encoding="utf-8")
    print(f"英文字幕已保存至 {english_path}")

    print("正在将英文字幕翻译成中文字幕（DeepSeek）...")
    chinese_texts = mp3tosrt.translate_texts([segment.text for segment in english_segments])
    chinese_segments = mp3tosrt.replace_texts(english_segments, chinese_texts)
    chinese_srt = mp3tosrt.render_srt(chinese_segments)
    chinese_path.write_text(chinese_srt, encoding="utf-8")
    print(f"中文字幕已保存至 {chinese_path}")


def main() -> None:
    try:
        video_path = prompt_video_path()
    except (ValueError, FileNotFoundError) as exc:
        print(exc)
        return

    try:
        print("正在提取音频轨为 MP3...")
        audio_path = extract_audio_to_mp3(video_path)
        print(f"音频已保存至 {audio_path}")
    except RuntimeError as exc:
        print(exc)
        return

    english_path, chinese_path = build_srt_paths(video_path)
    try:
        generate_subtitles_for_audio(audio_path, english_path, chinese_path)
    except RuntimeError as exc:
        print(exc)
        return


if __name__ == "__main__":
    main()
