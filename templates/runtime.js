// Shared helpers. Templates are pure functions of time: overlays.py calls
// window.renderFrame({t, duration, props, reveals, box}) once per frame, so every
// frame is reproducible and there are no CSS animations running on a clock.
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const progress = (t, start, len) => clamp((t - start) / len);
const easeOut = (p) => 1 - Math.pow(1 - p, 3);
const easeIn = (p) => p * p * p;
const easeOutBack = (p) => {
  const c1 = 1.6, c3 = c1 + 1;
  return 1 + c3 * Math.pow(p - 1, 3) + c1 * Math.pow(p - 1, 2);
};
// Opacity for "appear at `start`, fade out over the last `outLen` seconds".
const life = (t, duration, inLen = 0.25, outLen = 0.3, start = 0) =>
  easeOut(progress(t, start, inLen)) * (1 - easeIn(progress(t, duration - outLen, outLen)));

// "// AI AGENT" -> <span class="slash">//</span> AI AGENT
const labelHTML = (label) => {
  const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  const m = /^\s*\/\/\s*(.*)$/.exec(label || "");
  return m ? `<span class="slash">//</span> ${esc(m[1])}` : esc(label || "");
};
// Wrap listed words in <span class="hl">.
const highlightHTML = (text, words = []) => {
  const norm = (w) => w.toLowerCase().replace(/[^a-z0-9']/g, "");
  const hl = new Set(words.map(norm));
  return (text || "").split(" ").map((w) => {
    const esc = w.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
    return hl.has(norm(w)) ? `<span class="hl">${esc}</span>` : esc;
  }).join(" ");
};
const once = (fn) => { let done = false; return (...a) => { if (!done) { done = true; fn(...a); } }; };
