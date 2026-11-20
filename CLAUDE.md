# geosimplifiesai-editor

Editing pipeline for **Geo Simplifies AI** (@geosimplifiesai), a short-form video channel: 45 to 75 second vertical shorts for TikTok and YouTube Shorts. Geo records talking-head takes on an iPhone; this repo turns a raw take into a finished, branded export.

The source of truth for channel decisions is the Notion page **Command Center / Projects / Geo Simplifies AI (video channel)**. If Notion and this file disagree, Notion wins; update this file to match.

## How a clip gets edited

1. Geo drops a take in `$SIMPLIFY_ROOT/Raw`.
2. `ingest` probes it, picks the audio channel, extracts a 16 kHz mono WAV.
3. `transcribe` produces word-level timestamps (`transcript.json`) and a readable `transcript.txt`.
4. **Claude writes the edit plan** (`plan.json`), starting from `simplify draft-plan` (restart cuts, keeps, captions, framing) and the outline in Notion: what to keep, where captions break, which words get the orange highlight, where cards, checklist ticks and sound effects land. Claude also writes `plan.md`, a short human-readable summary for Geo to review.
5. `render` builds the cut deterministically from `plan.json`: trims, captions, overlays, audio, color, loudness.
6. `export` writes finals to `$SIMPLIFY_ROOT/Exports` and runs QA checks.
7. Geo reviews and gives notes. Claude edits `plan.json` and re-renders. Never hand-edit rendered video.

Judgment lives in the plan; rendering is code. Keep that split.

## Folders

- `$SIMPLIFY_ROOT` defaults to `~/Videos/Simplify AI`.
  - `Raw/` takes off the phone (never modified)
  - `Tools/` speech model, `SFX/`, `Music/`
  - `Exports/` finished cuts
  - `Work/<take-id>/` intermediates: wav, transcript, plan, proxies, overlay frames
- Media never goes in git. The repo holds code, templates, schemas and fixtures metadata only.

## Recording facts (affect editing)

- iPhone 16 Pro Max rear camera, vertical, 4K 30fps, HEVC, standard (BT.709) color. Files carry a -90° rotation flag; always honor rotation.
- Mic: DJI Mic Mini with **safety track on**: channel 1 is the normal track, channel 2 is a quieter backup. Use channel 1; switch to channel 2 for any span where channel 1 clips. No internal recording on the mic, so a dropout is lost audio; flag dropouts, don't hide them.
- Geo pauses a beat before and after each line and **restarts the whole sentence** on a stumble. Restarts are the cut points: keep the last complete attempt.
- Geo may go off-script and use his own examples. The edit follows what he actually said, not the outline.

## Format

- Output 1080×1920, 30 fps, H.264 High, AAC 48 kHz, yuv420p, BT.709.
- Target 45 to 75 seconds (outline target is usually 50 to 60).
- Structure: hook in 0 to 3 s (no intro, start on the first word), one idea with one analogy and one animated visual, grounded takeaway, sign-off.
- Pauses between lines trimmed to about 0.35 s (Geo, Nov 19, 2026; was 0.25 s, which ran short). Every cut gets a hard punch-in to mask it: the framing alternates between normal and about 12% tighter on the face (Geo, Nov 19, 2026).
- Keep text and overlays out of platform UI: avoid roughly the bottom 20% and the right-edge 10% of the frame (verify against current TikTok/Shorts overlays during QA).

## Brand

- Palette "Workshop Blueprint": Blueprint Cobalt `#2563EB` (light) / `#60A5FA` (dark), Safety Orange `#EA580C` (highlight), light bg `#F8FAFC`, dark bg `#0F172A`.
- Type: **Fraunces** for captions and headings, **Inter** for body, **JetBrains Mono** for labels and tags.
- Captions: lower-middle, chest level, 3 to 5 words per chunk, 1 to 2 lines max, Fraunces, key words in `#EA580C`. No lower-third name badge.
- Animated visuals: Dark Blueprint theme (`#0F172A` with a subtle grid, `#60A5FA` and `#EA580C` nodes). Floating upper-third cards for quick points; one full-screen cut for the core analogy, usually 4 to 6 s but it can run longer to fit the narration. The full-screen analogy is either the `blueprint-steps` template or a one-off HyperFrames clip in the same Dark Blueprint style (Geo, Nov 20, 2026); cards, checklist and sign-off stay as brand templates.
- Checklist and step reveals are synced to the word Geo says them on, not evenly spaced. (Geo's feedback on the first style test: it ran too fast.)
- Sign-off: "That was simple, let's see what we simplify next." Geo said "let's see what we **can** simplify next" in the first test; which wording is official is unconfirmed. Caption whatever he actually says.
- Writing rules for any on-screen text: plain language, no em dashes, no hype words.

## Audio

- Light noise reduction only; don't make the voice sound processed.
- Final loudness about -14 LUFS integrated, true peak at or below -1 dBTP.
- Sound effects from `Tools/SFX` (whoosh for transitions, pop for cards, tick per checklist step, soft ding on the takeaway, subtle hit on the hook). Keep them quiet; voice always leads.
- Music: export two versions. `*_nomusic.mp4` for TikTok (Geo adds a sound in the app) and `*_yt.mp4` with an optional low bed from `Tools/Music` (YouTube Audio Library), ducked under speech.
- Only use sounds and music whose license allows commercial use. Record the source of every asset in `assets.json`.
- AI-generated assets (sound effects, music) are fine to use; record whether each one is AI-generated alongside its source and license.

## Color

- Footage is standard color, not Log. Corrections are gentle: exposure, contrast, white balance, saturation.
- If the take starts with a white card or paper held to the camera, sample it for white balance, then cut it.
- All clips in a batch should match each other.

## Fact checking

The channel explains AI without the hype: no overpromising or sensationalizing what AI can do (not "AI can be your CEO" or "AI can replace your lawyer or accountant"). It is not anti-AI: the channel leans into using AI and shows what is and isn't possible. Before export, read the transcript for claims about what AI can do. Flag anything overstated or wrong in `plan.md` for Geo; don't silently cut it.

## Conventions

- Python 3.12 CLI (`simplify prep|ingest|transcribe|draft-plan|plan-check|render|color-match|style-test|export|doctor`; `prep` and `export --all` run a whole session), ffmpeg/ffprobe for media, whisper.cpp (Metal) for transcription, Playwright + Chromium for rendering HTML overlay templates to transparent frames.
- Every step is re-runnable and reads/writes files in `Work/<take-id>/`. No hidden state.
- `plan.json` is validated against `schemas/plan.schema.json` before rendering.
- Prefer fast proxy renders (540×960) while iterating; full res only for final export.
- Test fixture: the first test take `IMG_6157.MOV` (72 s, "What's an AI agent?"). It has two restarts (around 0:35 and 1:01) that a good plan must cut.

## After an edit

Tell Geo what changed and what to review. If the Notion MCP is connected, update the take's card in the Video Pipeline (Stage: Recorded → Editing → Ready) and keep the channel page's "Current state" accurate. Follow the Command Center rules: facts Geo stated or confirmed, "(unconfirmed)" otherwise.
