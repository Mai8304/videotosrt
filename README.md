# Whisper DeepSeek Subtitle Toolkit

一个命令行工具集，帮助你把教学录音或视频快速产出中英文字幕。音频部分基于 OpenAI Whisper `medium` 模型自动识别语种并生成英文字幕，再调用 DeepSeek Chat API 将英文转写结果批量翻译成简体中文；视频脚本则先提取音轨，随后复用同样的字幕流水线。

## 功能亮点

- 自动识别音频语种，Whisper `translate` 模式生成英文字幕
- 借助 DeepSeek Chat API 将英文字幕批量翻译成简体中文
- 支持直接处理 `mp3` 音频或 `mp4` 视频（自动抽取音轨）
- 输出符合 SRT 标准的 `<name>_en.srt`、`<name>_zh.srt`
- 兼容 CPU / Apple Silicon / CUDA，非 GPU 环境自动切换至全精度避免 NaN

## 目录结构

```
├── mp3tosrt.py      # 音频转字幕脚本（Whisper + DeepSeek）
├── mp4tosrt.py      # 视频转字幕脚本（调用 ffmpeg + mp3tosrt 流水线）
├── mp4tomp3.py      # 预留脚本，可扩展为独立的 mp4→mp3 工具
├── README.md
└── 示例输出文件
```

## 环境准备

1. **Python 3.9+**
2. **FFmpeg**  
   - macOS: `brew install ffmpeg`  
   - Windows: 下载官方二进制并加入 `PATH`  
   - Linux: 使用发行版包管理器安装
3. **Python 依赖**
   ```bash
   pip install -U openai-whisper torch requests
   ```
   > 建议在虚拟环境中安装。若使用 Apple Silicon，可参考 PyTorch 官方指南获取兼容版本。
4. **DeepSeek API Key**  
   运行脚本前在 shell 中导出密钥（避免写死在代码里）：
   ```bash
   export DEEPSEEK_API_KEY="sk-xxxxxxxxxxxxxxxx"
   ```

## 使用方法

### 从 MP3 生成字幕

```bash
python3 mp3tosrt.py
```

根据提示输入音频文件名（默认查找当前目录）。脚本会在同目录生成：

- `<name>_en.srt`：Whisper 自动生成的英文字幕
- `<name>_zh.srt`：DeepSeek 翻译得到的中文字幕

### 从 MP4 直接生成字幕

```bash
python3 mp4tosrt.py
```

流程：

1. 使用 `ffmpeg` 抽取音频，保存为同名 MP3。
2. 调用 `mp3tosrt` 生成英文 / 中文字幕。

最终会得到 MP3 音频副本以及两份 SRT 字幕文件。

## 常见问题

| 问题 | 解决办法 |
| ---- | -------- |
| 下载 Whisper 模型时报 `CERTIFICATE_VERIFY_FAILED` | 配置系统证书或手动把模型文件放到 `~/.cache/whisper/medium.pt`。 |
| 运行时提示未设置 API Key | 确认 `DEEPSEEK_API_KEY` 环境变量已导出且当前 shell 会话可访问。 |
| DeepSeek 返回非 JSON 内容导致解析报错 | 终端会显示返回片段，检查是否触发限流或错误提示后重试。 |
| 转换 MP4 提示找不到 ffmpeg | 安装 ffmpeg 并加入 `PATH`。 |

## 贡献指南

欢迎通过 Issue 分享新需求或问题，也欢迎 Fork 后提交 Pull Request。若你拓展了 `mp4tomp3.py` 或增加额外脚本，别忘了更新文档说明。

---

开源协议请按你的需求选择，并在仓库中补充 LICENSE 文件。
