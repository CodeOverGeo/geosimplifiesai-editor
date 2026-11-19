# geosimplifiesai-editor

Turns a raw talking-head take into a finished, branded short for Geo Simplifies AI. Pipeline, brand and format rules are in [CLAUDE.md](CLAUDE.md).

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Homebrew.

```bash
brew install ffmpeg-full whisper-cpp
uv sync
uv run playwright install chromium
uv run simplify doctor
```

Use `ffmpeg-full`, not `ffmpeg`: Homebrew's plain `ffmpeg` is built without libass, so it can't burn in captions. `ffmpeg-full` isn't put on PATH; the pipeline finds it in Homebrew's folder by itself.

`doctor` prints one line per check and the command or step that fixes anything missing. Warnings (like a missing test take) don't fail it.

## Config

| Variable | Default | |
|---|---|---|
| `SIMPLIFY_ROOT` | `~/Videos/Simplify AI` | Media folders: `Raw/`, `Tools/{SFX,Music,Fonts}`, `Exports/`, `Work/`. Created if missing. |
| `SIMPLIFY_WHISPER_MODEL` | `ggml-base.en.bin` | Model file in `Tools/`. Set to `ggml-small.en.bin` for better accuracy. |
| `SIMPLIFY_FFMPEG_DIR` | Homebrew's `ffmpeg-full/bin`, else PATH | Folder holding `ffmpeg` and `ffprobe`. |

Brand fonts (Fraunces, Inter, JetBrains Mono) can go in `Tools/Fonts` or be installed system-wide.

## Commands

| Command | Status |
|---|---|
| `simplify doctor` | done |
| `simplify ingest <file>` | done: writes `probe.json`, `audio_report.json`, `audio16k.wav`, `ch1_48k.wav`, `ch2_48k.wav` to `Work/<take-id>/` |
| `simplify transcribe <take-id>` | #3 |
| `simplify plan-check <take-id>` | #4 |
| `simplify render <take-id> [--proxy]` | #5 |
| `simplify color-match <take-ids...>` | #9 |
| `simplify export <take-id>` | #10 |

## Tests

```bash
uv run pytest
```
