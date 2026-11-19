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
| `simplify transcribe <take-id>` | done: writes `transcript.json` (segments with per-word times), `transcript.txt`, `silences.json`, `whisper_raw.json` |
| `simplify plan-check <take-id>` | #4 |
| `simplify render <take-id> [--proxy]` | #5 |
| `simplify color-match <take-ids...>` | #9 |
| `simplify export <take-id>` | #10 |

## Word timing

`transcribe` runs whisper.cpp on the Metal GPU with DTW token alignment (`-dtw <model> -nfa`; DTW needs flash attention off). Its plain token timestamps can be seconds off, so they're only used for models without a DTW preset.

- DTW starts run about 50 ms late, so they're pulled 50 ms earlier.
- The first word after each pause starts where the audio first reaches speech level (12 dB under the take's loud speech), so a breath or lip noise doesn't count. These are the cut points.
- A word ends at the next word's start, or where a pause begins if that's sooner.

On the fixture, all 21 line starts land within 80 ms of the audio onset. Mid-line words rely on DTW alone; spot-check them by ear.

## Tests

```bash
uv run pytest
```
