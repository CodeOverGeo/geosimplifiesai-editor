# Style test

The locked look for Geo Simplifies AI overlays and captions: a 10 s 1080x1920 sample with captions, the floating card, the full-screen blueprint cut and the sign-off, over a still as stand-in footage.

It rebuilds the style test Geo approved on Nov 15, 2026 (the original HTML didn't survive), with his one change applied: the checklist no longer runs fast. Each step reveals on its own beat, about a second apart, the way it will on the word he says it on in a real edit.

```bash
uv run simplify style-test --footage path/to/avatar.png
```

Writes `Work/style-test/style_test.mp4` (add `--proxy` for 540x960). Without `--footage` the background is plain slate.

If a change to `templates/` or `captions.py` alters this video, that's a change to the brand look: check it with Geo.
