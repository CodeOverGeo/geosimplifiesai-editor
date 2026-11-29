# geosimplifiesai-editor

Deterministic Python media pipeline that turns a raw 4K talking-head iPhone take into finished, branded vertical shorts (`1080x1920`, TikTok + YouTube Shorts) for **Geo Simplifies AI** (`@geosimplifiesai`). Pipeline, brand, and format rules live in [CLAUDE.md](CLAUDE.md).

## Architecture Overview

Judgment lives in a declarative JSON edit plan (`plan.json`); rendering is deterministic code:

- **Dual-Channel Ingest & Word-Level Alignment:** Extracts audio from 4K HEVC takes, detects clipping/dropouts across primary and DJI Mic Mini safety tracks, and runs `whisper.cpp` on Metal with DTW token alignment plus speech-onset snapping so cuts land within 80 ms of audio onset.
- **Schema-Validated Edit Plans (`schemas/plan.schema.json`):** `simplify draft-plan` detects spoken sentence restarts, chunks 2-line captions, locates face centers for alternating 12% punch-in cuts, and emits `plan.json` + a human-readable `plan.md` review brief. `simplify plan-check` enforces schema, safe-zone, font-metric, and timing invariants before a single frame renders.
- **Reproducible Overlays, Captions & 3D LUT Color:** Renders HTML/CSS motion templates (`templates/`) frame-by-frame to transparent RGBA PNGs via Playwright Chromium, builds a static `FrauncesCaption.ttf` face so `libass` line breaks match measured metrics, and generates a 33-point BT.709 `.cube` 3D LUT from white-card sampling and batch median color matching.
- **Broadcast Loudness & Automated Export QA:** Crossfades to the safety track on clipped spans, ducks music via sidechain compression, normalizes integrated loudness to `-14 LUFS` (`<= -1 dBTP`), and writes per-video QA reports (`_qa.md`) with safe-zone contact sheets and licensed asset manifests.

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
| `SIMPLIFY_WHISPER_MODEL` | `ggml-small.en.bin` | Model file in `Tools/`. `ggml-base.en.bin` is faster but mishears more ("and agent" for "an agent"). |
| `SIMPLIFY_FFMPEG_DIR` | Homebrew's `ffmpeg-full/bin`, else PATH | Folder holding `ffmpeg` and `ffprobe`. |

Brand fonts (Fraunces, Inter, JetBrains Mono) can go in `Tools/Fonts` or be installed system-wide.

## Commands

| Command | Status |
|---|---|
| `simplify doctor` | done |
| `simplify ingest <file>` | done: writes `probe.json`, `audio_report.json`, `audio16k.wav`, `ch1_48k.wav`, `ch2_48k.wav` to `Work/<take-id>/` |
| `simplify transcribe <take-id>` | done: writes `transcript.json` (segments with per-word times), `transcript.txt`, `silences.json`, `whisper_raw.json` |
| `simplify draft-plan <take-id> [--force] [--no-face]` | done: drafts `plan.json` and `plan.md` from the transcript (restart cuts, keeps, captions, zoom center from face detection, card box, hook sfx, flags) |
| `simplify plan-check <take-id or folder>` | done: validates `plan.json` against `schemas/plan.schema.json` and the rules below |
| `simplify render <take-id> [--proxy]` | done through audio: `timemap.json`, `cut[_proxy].mov`, `mix_nomusic.wav`, `mix_yt.wav`, `assets.json`, `audio_mix.json`, then `render_proxy.mp4` (540x960) or `render.mp4` (1080x1920) with overlays, captions and the no-music mix. No `.srt` sidecar: an uploaded caption file would add the platform's captions on top of ours. Color from the plan is applied in the cut pass (`color.cube`, `color.json`) |
| `simplify color-match <take-ids...> [--write]` | done: suggests `color` settings so a batch matches (`Work/color_match.json`); `--write` puts them in each plan |
| `simplify style-test [--footage IMG] [--proxy]` | done: renders the locked look (`templates/style-test`) |
| `simplify prep [files...] [--force] [--redraft] [--no-draft] [--no-color]` | done: for every take (default: all videos in `Raw/`) ingest, transcribe and draft a plan, skipping what's done, then color-match the session; one summary table |
| `simplify export <take-ids...>` / `--all` | done: full-res render, then `Exports/<take-id>_nomusic.mp4` (TikTok), `_yt.mp4` (YouTube, same picture with the music mix), `_qa.md`, `_contact.jpg`, `_assets.json`. Several takes or `--all` end with one QA table. Exits non-zero if any QA check fails |

## Word timing

`transcribe` runs whisper.cpp on the Metal GPU with DTW token alignment (`-dtw <model> -nfa`; DTW needs flash attention off). Its plain token timestamps can be seconds off, so they're only used for models without a DTW preset.

- DTW starts run about 50 ms late, so they're pulled 50 ms earlier.
- The first word after each pause starts where the audio first reaches speech level (12 dB under the take's loud speech), so a breath or lip noise doesn't count. These are the cut points.
- A word ends at the next word's start, or where a pause begins if that's sooner.

On the fixture, all 21 line starts land within 80 ms of the audio onset. Mid-line words rely on DTW alone; spot-check them by ear.

## A recording session

```bash
uv run simplify prep            # every take in Raw/: ingest, transcribe, draft plan, color-match
# Claude finishes each Work/<take-id>/plan.json and plan.md; Geo reviews the proxies
uv run simplify render <take-id> --proxy
uv run simplify export --all    # every take with a plan, one QA table at the end
```

`prep` can be re-run after adding takes: finished steps are skipped. `--force` redoes ingest and transcription; plans are only replaced with `--redraft`, since a plan may already be reviewed. Color-match runs across all the session's takes; suggestions go into plans drafted in that run and into `Work/color_match.json`, never over an existing plan. A take that fails is reported in the table and the rest carry on.

## Writing the edit plan

Claude writes `Work/<take-id>/plan.json` and `plan.md`; render builds the cut from the plan; nothing is decided in code. The reference example is [`fixtures/IMG_6157/`](fixtures/IMG_6157/) (plan, summary, and the transcript, silences and probe it was written from).

**Start with `simplify draft-plan <take-id>`.** It cuts restarts (a line whose first three words repeat a line from the last 20 s; the earlier attempt and everything up to the retake go), pads keep spans, chunks captions (3 to 5 words, natural breaks, never ending on "a"/"the"/"to", measured to 2 lines), finds Geo's face in a few frames to set `zoom.center` and a card box that clears it, adds a `hit` on the hook and the music bed if there's exactly one, and turns dropouts and unfixable clipping into flags. On the fixture it matches the hand-written plan's cuts within 0.1 s and 29 of 33 caption starts. Then review and finish it:

**Inputs:** `transcript.json` (word times), `silences.json`, `audio_report.json` (clipping, dropouts), and the outline from the take's Notion card. The edit follows what Geo actually said, not the outline.

**Every time in the plan is a source time**: seconds into the original take, read straight off `transcript.json`. Render maps them onto the cut.

1. **Keep.** Read `transcript.txt` and find restarts: Geo stops and says the whole sentence again. Keep the last complete attempt. Make `keep` spans that start about 0.12 s before the first word and end about 0.22 s after the last, so a join leaves about a 0.35 s pause (the default `pause_target`). The first span starts on the first word (no intro). Don't trim pauses inside a span; `pause_target` does that. Set `zoom` (usually `{"amount": 1.12, "center": [0.5, 0.35]}`, with `center` on the face) so every cut alternates between wide and punched in; render does the framing on the 4K source, so the tight pieces stay sharp.
2. **Captions.** 3 to 5 words, at most 2 lines, from a word's start to a word's end. Use Geo's words; fix spelling only (its/it's, "an agent" misheard as "and agent"). Highlight one or two key words per chunk, as they're written in `text`.
3. **Overlays.** `card` in the upper third for a quick point (`box` in output pixels, clear of the bottom 20% and right 10%). One full-screen cut for the core analogy: `blueprint-steps` when it's a goal-and-steps idea, with each `reveal` on the word Geo says it on (set `word` so plan-check can confirm), or a HyperFrames `clip` for anything else. `signoff` for the end beat.
4. **Sound.** `hit` on the hook, `pop` for cards, `whoosh` into and out of full-screen, `tick` per checklist step, `ding` on the takeaway. `gain_db` is the effect's loudest moment relative to the voice's average loudness: -12 to -18 sits clearly under the voice.
5. **Color.** Run `simplify color-match <take-ids...>` for the session's takes and copy the suggestions into `color` (or use `--write`). If a take opens with a white card held to the camera, set `color.white_card` to its time and box and make sure that span is cut. Keep values gentle; the footage is already standard color.
6. **Flags.** Read the transcript for claims about what AI can do and flag anything overstated (`fact-check`), plus dropouts and clipping from `audio_report.json`, caption spelling fixes (`wording`), and length. Never cut a problem silently.
7. Run `simplify plan-check <take-id>` until it shows 0 errors. Warnings are for Geo.

**plan-check rules.** Errors: schema; keep spans in order and inside the take; the cut opens within 0.25 s of the first word; captions 3 to 5 words, 2 lines at most (measured with the caption font, so it matches the render; estimated from character counts only if Fraunces is missing), in kept material and not overlapping; highlights present in the text; overlays in kept material and inside the safe zone; reveals inside their overlay and in order; sfx in kept material. Warnings: a keep edge cutting into a word, a caption edge off a word edge, a reveal not on its `word`, a cue inside the part of a pause render removes, missing SFX files, cut length outside 45 to 75 s.

### `plan.md`

A short summary Geo can read in a minute. Times are positions in the original take.

```markdown
# <take-id>: <title>

**Cut:** about N s from an M s take. K pieces kept, R retakes removed, pauses trimmed to P s.
Times below are positions in the original take.

## Needs your call
- Decisions only Geo can make (length, unconfirmed wording, anything flagged).

## Cuts
| Removed | Why |

## On screen
- Hook, cards, the full-screen visual and what it reveals on which word, takeaway, sign-off.

## Fact check
- Claim, timestamp, what's off, a suggested fix.

## Caption fixes
- Spelling changes from the transcript.
```

## Captions

Fraunces ships as a variable font whose default is Black weight with the "wonky" glyphs on, and libass would render exactly that. So render builds a fixed caption face from it (SemiBold, display optical size, wonky off) into `Work/.fonts/FrauncesCaption.ttf`, and both line breaking and the burn-in use that file.

- Size is set as a 76 px em at 1080 wide. libass sizes fonts by their Windows line height, so the ASS `Fontsize` is derived from the font's metrics.
- One line if it fits in 852 px (x 90 to 942, clear of the right-edge 10%); otherwise the most balanced two-line split. Breaks are written into the ASS, so libass never re-wraps.
- Bottom line's baseline at y 1400: chest level, above the bottom 20%.
- White text, navy outline and soft shadow; highlighted words in `#EA580C`.
- A caption shows from its first word to its last plus 0.12 s; gaps under 0.35 s between captions are closed so they don't flicker.

## Overlays

Templates live in `templates/` (`card`, `blueprint-steps`, `signoff`; shared `base.css` and `runtime.js`). Each is a page whose `window.renderFrame({t, duration, props, reveals, box})` draws one moment, so frames are reproducible. Render loads it in Playwright's Chromium with the brand fonts from `Tools/Fonts`, screenshots every frame at 30 fps with a transparent background, and saves each as RGBA (Chromium writes fully opaque frames as RGB; a format switch mid-sequence makes ffmpeg drop frames). Frames are cached in `Work/<take-id>/overlays/<quality>/<hash>/`.

- `card`: floating upper-third card, mono label plus a Fraunces line. Pops in, holds, fades.
- `blueprint-steps`: full-screen Dark Blueprint cut. Goal, then a checklist that's visible but dim and ticks orange at each `step-N` reveal (the word Geo says it on), then Done. Content stays above y 1150 so captions fit underneath.
- `signoff`: the catchphrase as Geo said it plus the handle. Set `hide_captions` on it so the words appear once.
- `clip`: a video file played full-screen, for the per-video analogy when no template fits (made with HyperFrames). It fills the frame, holds its last frame if it's shorter than the overlay, and is cut at the overlay's end; its own audio is ignored.

### Making a clip with HyperFrames

1. Find the beat's length on the cut: the overlay's `start` and `end` in source time, with pauses trimmed (render's `timemap.json`, or `draft-plan`/`plan-check` output). Aim the clip at that length; a shorter clip holds its last frame.
2. Compose it in HyperFrames at 1080x1920, 30 fps, in the Dark Blueprint style: `#0F172A` background with a subtle grid, `#60A5FA` and `#EA580C` nodes and accents, Fraunces for headings, JetBrains Mono for labels. Keep text above about y 1150 and out of the right 10%, because captions sit on top at chest level. Time any reveals to the words Geo says them on (offsets from the transcript).
3. Save the MP4 as `Work/<take-id>/clips/<name>.mp4` (media stays out of git) and add the overlay:

```json
{ "template": "clip", "start": 39.81, "end": 49.67, "fullscreen": true, "props": { "file": "clips/analogy.mp4" } }
```

`plan-check` errors if the file is missing, outside the take's folder, or the overlay isn't full-screen.

Render runs in two passes: the cut (pieces joined, scaled) into `cut[_proxy].mov` with uncompressed audio, then overlays and captions on top of that and the delivery encode. One pass with ~20 seeked inputs plus overlay inputs stalled ffmpeg.

`templates/style-test/` is the locked look: `simplify style-test --footage <avatar.png>` renders it. A change that alters that video is a brand change; check it with Geo.

## Audio

Render builds two mixes from the cut, both at about -14 LUFS integrated with true peak under -1 dBTP:

- `mix_nomusic.wav`: voice + sound effects (TikTok; Geo adds a sound in the app). The rendered video uses this one.
- `mix_yt.wav`: the same plus the plan's music bed from `Tools/Music`, ducked under speech with a sidechain compressor (YouTube).

Steps:
1. **Voice.** `voice_48k.wav` is channel 1 with every clipped span from `audio_report.json` replaced by the safety track, raised by `ch2_gain_db`, with 10 ms crossfades. Dropouts stay flagged, never hidden.
2. **Cleanup.** High-pass at 80 Hz, light FFT noise reduction (8 dB, tracking the noise floor), gentle 3:1 compression.
3. **Sound effects.** Each plan cue plays its file from `Tools/SFX` (named file, or the first matching `<sound>*`) at its cut time. Leading silence is trimmed so the effect lands on its word; a `whoosh` starts early by its peak time so its loudest moment lands on the cut. Each file is measured (padded with silence, since a 50 ms tick can't fill the meter's 400 ms window) and set so its loudest moment sits `gain_db` from the voice's loudness, whatever level the file was mastered at; boosts are capped at 30 dB. Missing files are skipped with a warning.
4. **Loudness.** Measure, gain to -14 LUFS, limit at -2 dBFS, re-measure and correct until within 0.3 LU.
5. **Checks.** The loudest moment of effects + music must sit at least 6 LU under the voice, and true peak under -1 dBTP; `audio_mix.json` has the numbers.

`assets.json` lists every effect and music file used, its cue times, and the `source` and `license` recorded for it in `Tools/SFX/sources.json` or `Tools/Music/sources.json`:

```json
{ "pop.wav": { "source": "https://soundza.com/sound/pop", "license": "Soundza Standard License", "ai_generated": false } }
```

A file with nothing recorded is a warning: only use sounds whose license allows commercial use. AI-generated sounds are fine; record `ai_generated` so `assets.json` shows it. The current set comes from [Soundza](https://soundza.com) (free for commercial use, no attribution required).

## Color

The plan's `color` block (exposure in stops, contrast, saturation, temperature, tint) becomes one 33-point 3D LUT, `Work/<take-id>/color.cube`, applied in the cut pass after scaling. Overlays and captions go on in the finish pass, so brand colors are never shifted. All-default settings write no LUT and change nothing.

- The math runs on BT.709 RGB: linearize (gamma 2.4), white-card and temperature/tint gains (scaled so grey keeps its brightness), exposure, back to gamma, contrast around mid-grey, saturation around BT.709 luma.
- Conversions into and out of RGB name the BT.709 matrix explicitly. An identity LUT round trip on the fixture changes 0.011 code values on average.
- `white_card`: render samples the box at that time, framed like the render, and neutralizes it. The span must be cut; plan-check enforces it.
- `lut`: an optional brand LUT in `Tools/`, applied after the plan's LUT. Off unless set.
- `simplify color-match` samples 9 frames across each take's kept material. For each take it suggests settings that correct half of the colour cast in near-grey areas (walls aren't always white) and match the batch median for exposure, contrast and saturation. Values are clamped to gentle ranges.

## Export and QA

`simplify export <take-id>` renders at full resolution, copies the render as the TikTok final, and remuxes the same video stream with `mix_yt.wav` for YouTube (no second encode, so the pictures are identical). The length is set from the cut, not `-shortest`, which drops the last frames when copying video.

`<take-id>_qa.md` checks, per file: format (H.264 High, 1080x1920, 30 fps, yuv420p, BT.709 tags, AAC 48 kHz), faststart (moov before mdat), audio and video the same length, loudness within 1 LU of -14 LUFS, true peak at or under -1 dBTP. Per take: length 45 to 75 s (warning), plan-check errors, captions at most 2 measured lines, every sound and music file with a recorded source and license (AI-generated ones are listed), and the audio mix warnings. It also lists the plan's flags for Geo and embeds a contact sheet: a frame every 3 s with the bottom 20% and right 10% shaded red.

Geo still plays both files on the iPhone and uploads one as a private draft before posting.

## Tests

```bash
uv run pytest
```

GitHub Actions runs the suite on every pull request and push to `main` (`.github/workflows/tests.yml`): Ubuntu 24.04 with its ffmpeg (which has libass), Python 3.12 via `uv`, the three OFL brand fonts from google/fonts, and Playwright Chromium, so caption and overlay tests run too. Tests that need a local whisper model skip in CI.
