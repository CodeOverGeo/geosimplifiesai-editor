"""Batch commands for a recording session (8 to 10 shorts, one file each).

`simplify prep [files...]`   ingest, transcribe and draft a plan for every take, then
                             color-match the session. No files: every video in Raw/.
`simplify export --all`      export every take that has a plan (or name the take-ids).

Each step is skipped when its output already exists (unless --force), so prep can be
re-run after adding takes. A take that fails is reported and the rest carry on.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from simplify.config import Config
from simplify.media import MediaError

VIDEO_EXTS = {".mov", ".mp4", ".m4v"}


@dataclass
class TakeResult:
    take_id: str
    steps: list[str] = field(default_factory=list)  # "ingest", "transcribe (skipped)", ...
    error: str | None = None
    notes: list[str] = field(default_factory=list)
    length: float | None = None
    drafted: bool = False


def raw_videos(config: Config) -> list[Path]:
    return sorted(p for p in config.raw.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS) \
        if config.raw.is_dir() else []


def _default_steps() -> dict[str, Callable]:
    from simplify.draft import draft_plan
    from simplify.ingest import ingest
    from simplify.transcribe import transcribe

    return {"ingest": ingest, "transcribe": transcribe, "draft": draft_plan}


def prep(
    config: Config, files: list[str], force: bool = False, draft: bool = True, match_color: bool = True,
    steps: dict[str, Callable] | None = None, redraft: bool = False,
) -> tuple[list[TakeResult], dict | None]:
    """`force` redoes ingest and transcription; plans are only replaced with `redraft`,
    since a plan may already have been reviewed and finished by hand."""
    from simplify.ingest import take_id_for

    steps = steps or _default_steps()
    sources = [Path(f).expanduser() for f in files] if files else raw_videos(config)
    results: list[TakeResult] = []
    for src in sources:
        tid = take_id_for(src)
        r = TakeResult(tid)
        results.append(r)
        work = config.work / tid
        try:
            if force or not (work / "probe.json").is_file() or not (work / "audio16k.wav").is_file():
                out = steps["ingest"](config, str(src))
                r.steps.append("ingest")
                a = out.get("audio", {}) if isinstance(out, dict) else {}
                r.notes += a.get("flags", [])
            else:
                r.steps.append("ingest (done)")
            if force or not (work / "transcript.json").is_file():
                steps["transcribe"](config, tid)
                r.steps.append("transcribe")
            else:
                r.steps.append("transcribe (done)")
            if draft:
                if (work / "plan.json").is_file() and not redraft:
                    r.steps.append("draft (plan exists)")
                else:
                    d = steps["draft"](config, tid, force=True)
                    r.steps.append("draft")
                    r.drafted = True
                    r.length = d.get("length")
                    restarts = d.get("restarts", [])
                    if restarts:
                        r.notes.append(f"{len(restarts)} restart(s) cut")
                    errors = [i for i in d.get("issues", []) if getattr(i, "level", "") == "error"]
                    if errors:
                        r.notes.append(f"plan-check: {len(errors)} error(s)")
        except (MediaError, OSError) as e:
            r.error = str(e).splitlines()[0]
    matched = None
    ok = [r.take_id for r in results if r.error is None]
    if match_color and ok:
        matched = match_session_color(config, ok, [r.take_id for r in results if r.drafted])
    return results, matched


def match_session_color(config: Config, take_ids: list[str], drafted: list[str]) -> dict | None:
    """Color-match the whole session; write the suggestions only into plans drafted in this
    run (never over a plan someone has already reviewed)."""
    from simplify.color import color_match

    try:
        result = color_match(config, take_ids, write=False)
    except MediaError:
        return None
    for tid in drafted:
        plan_f = config.work / tid / "plan.json"
        if plan_f.is_file():
            plan = json.loads(plan_f.read_text())
            plan["color"] = {**(plan.get("color") or {}), **result["takes"][tid]["suggested"]}
            plan_f.write_text(json.dumps(plan, indent=2) + "\n")
    result["written_to"] = drafted
    return result


def takes_with_plans(config: Config) -> list[str]:
    if not config.work.is_dir():
        return []
    return sorted(d.name for d in config.work.iterdir() if d.is_dir() and (d / "plan.json").is_file())


def export_many(config: Config, take_ids: list[str], export_fn: Callable | None = None) -> list[dict]:
    if export_fn is None:
        from simplify.export import export as export_fn
    rows = []
    for tid in take_ids:
        try:
            res = export_fn(config, tid)
            s = res["stats"]["nomusic"]
            rows.append({"take_id": tid, "length": s["duration"], "lufs": s["lufs"], "true_peak": s["true_peak"],
                         "fails": len(res["fails"]), "warns": len(res["warns"]), "report": res["report"].name,
                         "error": None, "fail_names": [c.name for c in res["fails"]]})
        except (MediaError, OSError) as e:
            rows.append({"take_id": tid, "error": str(e).splitlines()[0]})
    return rows


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    fmt = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip()  # noqa: E731
    return [fmt(headers), fmt(["-" * w for w in widths]), *(fmt(r) for r in rows)]


def prep_lines(results: list[TakeResult], matched: dict | None) -> list[str]:
    rows = []
    for r in results:
        status = "FAILED" if r.error else "ok"
        did = ", ".join(s for s in r.steps if "(" not in s) or "nothing new"
        length = f"{r.length:.1f} s" if r.length else ""
        notes = r.error if r.error else "; ".join(r.notes)
        rows.append([r.take_id, status, did, length, notes])
    lines = table(["take", "status", "ran", "cut", "notes"], rows)
    if matched:
        ref = matched["reference"]
        lines.append(f"color-match across {len(matched['takes'])} take(s): reference luma {ref['luma_median']:.3f}; "
                     + (f"written into {len(matched['written_to'])} new plan(s)" if matched["written_to"]
                        else "suggestions in Work/color_match.json (existing plans untouched)"))
    failed = sum(r.error is not None for r in results)
    lines.append(f"{len(results)} take(s), {failed} failed. Next: finish each plan (see its plan.md), then `simplify export --all`.")
    return lines


def export_lines(rows: list[dict]) -> list[str]:
    body = []
    for r in rows:
        if r["error"]:
            body.append([r["take_id"], "FAILED", "", "", "", r["error"]])
        else:
            status = "ready" if not r["fails"] else "NOT READY"
            detail = ", ".join(r["fail_names"]) if r["fails"] else f"{r['warns']} warning(s), see {r['report']}"
            body.append([r["take_id"], status, f"{r['length']:.1f} s", f"{r['lufs']:.1f}", f"{r['true_peak']:.1f}", detail])
    lines = table(["take", "status", "length", "LUFS", "peak", "QA"], body)
    ready = sum(1 for r in rows if not r["error"] and not r["fails"])
    lines.append(f"{ready} of {len(rows)} ready in Exports/.")
    return lines
