"""`simplify` command line. Each step reads and writes files in Work/<take-id>/."""

from __future__ import annotations

import argparse
import sys

from simplify import __version__
from simplify.config import load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="simplify", description=__doc__)
    p.add_argument("--version", action="version", version=f"simplify {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="<command>")

    s = sub.add_parser("ingest", help="probe a take, pick the audio channel, extract a 16 kHz WAV")
    s.add_argument("file", help="take in Raw/, e.g. IMG_6157.MOV")

    s = sub.add_parser("transcribe", help="word-level transcript with whisper.cpp")
    s.add_argument("take_id")

    s = sub.add_parser("draft-plan", help="draft plan.json from the transcript: restart cuts, captions, framing")
    s.add_argument("take_id")
    s.add_argument("--force", action="store_true", help="replace an existing plan.json")
    s.add_argument("--no-face", action="store_true", help="skip face detection (zoom center defaults to 0.5, 0.35)")

    s = sub.add_parser("plan-check", help="validate Work/<take-id>/plan.json")
    s.add_argument("take_id", help="take-id in Work/, or a folder holding plan.json")

    s = sub.add_parser("render", help="build the cut from plan.json")
    s.add_argument("take_id")
    s.add_argument("--proxy", action="store_true", help="fast 540x960 render")

    s = sub.add_parser("color-match", help="suggest color settings so takes from one session match")
    s.add_argument("take_ids", nargs="+")
    s.add_argument("--write", action="store_true", help="write the suggestions into each take's plan.json")

    s = sub.add_parser("export", help="full-res finals and QA report into Exports/")
    s.add_argument("take_ids", nargs="*", metavar="take_id")
    s.add_argument("--all", action="store_true", help="every take in Work/ that has a plan.json")

    s = sub.add_parser("prep", help="ingest, transcribe and draft plans for a session's takes, then color-match")
    s.add_argument("files", nargs="*", help="takes to prep (default: every video in Raw/)")
    s.add_argument("--force", action="store_true", help="redo ingest and transcription even if done")
    s.add_argument("--redraft", action="store_true", help="replace existing plans with fresh drafts")
    s.add_argument("--no-draft", action="store_true", help="stop after transcription")
    s.add_argument("--no-color", action="store_true", help="skip color-match")

    s = sub.add_parser("style-test", help="render the locked brand look (templates/style-test) over stand-in footage")
    s.add_argument("--footage", help="image or clip to use as the background (e.g. the avatar)")
    s.add_argument("--proxy", action="store_true", help="fast 540x960 render")

    sub.add_parser("doctor", help="check this machine has everything the pipeline needs")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()

    if args.command == "doctor":
        from simplify.doctor import run_doctor

        return run_doctor(config)

    config.ensure_dirs()

    if args.command == "ingest":
        from simplify.ingest import ingest, summary_lines
        from simplify.media import MediaError

        try:
            result = ingest(config, args.file)
        except MediaError as e:
            print(f"simplify ingest: {e}", file=sys.stderr)
            return 1
        print("\n".join(summary_lines(result)))
        return 0

    if args.command == "transcribe":
        from simplify.media import MediaError
        from simplify.transcribe import transcribe

        try:
            result = transcribe(config, args.take_id)
        except MediaError as e:
            print(f"simplify transcribe: {e}", file=sys.stderr)
            return 1
        t, s = result["transcript"], result["silences"]["silences"]
        words = sum(len(seg["words"]) for seg in t["segments"])
        print(f"transcribed {t['take_id']} -> {result['work']}")
        print(f"  {len(t['segments'])} segments, {words} words, {len(s)} silences; timing {t['word_timing']}")
        return 0

    if args.command == "plan-check":
        from pathlib import Path

        from simplify.captions import measurer_for
        from simplify.plan_check import load_and_check

        given = Path(args.take_id).expanduser()
        work = given if given.is_dir() else config.work / args.take_id
        issues, summary = load_and_check(work, sfx_dir=config.sfx, measure=measurer_for(config))
        errors = [i for i in issues if i.level == "error"]
        print(f"plan-check {work / 'plan.json'}")
        for i in issues:
            print(i.line())
        if summary:
            length = f", cut about {summary['cut_seconds']} s" if "cut_seconds" in summary else ""
            print(f"  {summary['keeps']} keeps, {summary['captions']} captions, "
                  f"{summary['overlays']} overlays, {summary['sfx']} sfx{length}")
        print(f"{len(errors)} error(s), {len(issues) - len(errors)} warning(s).")
        return 1 if errors else 0

    if args.command == "draft-plan":
        from simplify.draft import draft_plan
        from simplify.media import MediaError

        try:
            r = draft_plan(config, args.take_id, force=args.force, detect=not args.no_face)
        except MediaError as e:
            print(f"simplify draft-plan: {e}", file=sys.stderr)
            return 1
        p = r["plan"]
        errors = [i for i in r["issues"] if i.level == "error"]
        print(f"drafted {r['work'] / 'plan.json'} (and plan.md)")
        print(f"  {len(p['keep'])} keeps, {len(r['restarts'])} restart(s) cut, {len(p['captions'])} captions, "
              f"cut about {r['length']:.1f} s")
        for x in r["restarts"]:
            print(f"  cut   {x['cut_start']:6.2f}-{x['cut_end']:6.2f}  dropped \"{x['dropped'][:70]}\"")
        print(f"  zoom  {p['zoom']['center']} ({r['framing_note']}); card box {r['card_note']}")
        print(f"  plan-check: {len(errors)} error(s), {len(r['issues']) - len(errors)} warning(s)")
        for i in errors:
            print(i.line())
        print("  next: highlights, overlays, sound cues, fact-check flags (see plan.md)")
        return 1 if errors else 0

    if args.command == "export":
        from simplify.export import export, summary_lines
        from simplify.media import MediaError
        from simplify.session import export_lines, export_many, takes_with_plans

        ids = takes_with_plans(config) if args.all else args.take_ids
        if not ids:
            print("simplify export: name take-ids or pass --all" + (" (no plans in Work/)" if args.all else ""),
                  file=sys.stderr)
            return 1
        if len(ids) == 1 and not args.all:
            try:
                result = export(config, ids[0])
            except MediaError as e:
                print(f"simplify export: {e}", file=sys.stderr)
                return 1
            print("\n".join(summary_lines(result, ids[0])))
            return 1 if result["fails"] else 0
        rows = export_many(config, ids)
        print("\n".join(export_lines(rows)))
        return 1 if any(r["error"] or r["fails"] for r in rows) else 0

    if args.command == "prep":
        from simplify.session import prep, prep_lines

        results, matched = prep(config, args.files, force=args.force, draft=not args.no_draft,
                                match_color=not args.no_color, redraft=args.redraft)
        if not results:
            print(f"simplify prep: no videos given and none in {config.raw}", file=sys.stderr)
            return 1
        print("\n".join(prep_lines(results, matched)))
        return 1 if any(r.error for r in results) else 0

    if args.command == "color-match":
        from simplify.color import color_match
        from simplify.media import MediaError

        try:
            result = color_match(config, args.take_ids, write=args.write)
        except MediaError as e:
            print(f"simplify color-match: {e}", file=sys.stderr)
            return 1
        ref = result["reference"]
        print(f"reference: median luma {ref['luma_median']:.3f}, contrast {ref['contrast_std']:.3f}, "
              f"saturation {ref['saturation_mean']:.3f}")
        for tid, r in result["takes"].items():
            m, s = r["measured"], r["suggested"]
            cast = ", ".join(f"{c} {v:.3f}" for c, v in zip("rgb", m["neutral_rgb"]))
            print(f"  {tid}: neutral areas {cast} -> " + ", ".join(f"{k} {v}" for k, v in s.items()))
        print("written to plan.json" if args.write else "suggestions only; add --write to put them in the plans")
        return 0

    if args.command == "style-test":
        from pathlib import Path

        from simplify.media import MediaError
        from simplify.style_test import render_style_test

        try:
            footage = Path(args.footage).expanduser() if args.footage else None
            result = render_style_test(config, footage, proxy=args.proxy)
        except MediaError as e:
            print(f"simplify style-test: {e}", file=sys.stderr)
            return 1
        w, h = result["size"]
        print(f"rendered {result['out']} ({w}x{h}) in {result['seconds']:.1f} s")
        return 0

    if args.command == "render":
        from simplify.media import MediaError
        from simplify.render import render

        try:
            result = render(config, args.take_id, proxy=args.proxy)
        except MediaError as e:
            print(f"simplify render: {e}", file=sys.stderr)
            return 1
        tm = result["timemap"]
        w, h = result["size"]
        print(f"rendered {result['out']}")
        print(f"  {tm['duration']:.1f} s cut from {len(tm['pieces'])} pieces, {w}x{h}, "
              f"took {result['seconds']:.1f} s")
        for name, s in result["mix"].loudness.items():
            bed = f", sfx/music {s['bed_under_voice_lu']} LU under voice" if "bed_under_voice_lu" in s else ""
            print(f"  mix {name:<8} {s['lufs']} LUFS, true peak {s['true_peak']} dBTP{bed}")
        d = result["delivered"]
        print(f"  delivered {d['lufs']} LUFS, true peak {d['true_peak']} dBTP (after AAC)")
        if result["swapped"]:
            print(f"  swapped in the safety track for {result['swapped']} clipped span(s)")
        for warning in result["mix"].warnings:
            print(f"  warn   {warning}")
        return 0

    raise AssertionError(f"unhandled command {args.command}")  # argparse only allows known ones


if __name__ == "__main__":
    sys.exit(main())
