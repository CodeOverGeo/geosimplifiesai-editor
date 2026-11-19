"""`simplify` command line. Each step reads and writes files in Work/<take-id>/."""

from __future__ import annotations

import argparse
import sys

from simplify import __version__
from simplify.config import load_config

# Subcommand -> GitHub issue that implements it.
STUBS = {
    "transcribe": 3,
    "plan-check": 4,
    "render": 5,
    "color-match": 9,
    "export": 10,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="simplify", description=__doc__)
    p.add_argument("--version", action="version", version=f"simplify {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="<command>")

    s = sub.add_parser("ingest", help="probe a take, pick the audio channel, extract a 16 kHz WAV")
    s.add_argument("file", help="take in Raw/, e.g. IMG_6157.MOV")

    s = sub.add_parser("transcribe", help="word-level transcript with whisper.cpp")
    s.add_argument("take_id")

    s = sub.add_parser("plan-check", help="validate Work/<take-id>/plan.json")
    s.add_argument("take_id")

    s = sub.add_parser("render", help="build the cut from plan.json")
    s.add_argument("take_id")
    s.add_argument("--proxy", action="store_true", help="fast 540x960 render")

    s = sub.add_parser("color-match", help="suggest color settings so takes from one session match")
    s.add_argument("take_ids", nargs="+")

    s = sub.add_parser("export", help="full-res finals and QA report into Exports/")
    s.add_argument("take_id")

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

    issue = STUBS[args.command]
    print(f"simplify {args.command}: not implemented yet (issue #{issue})", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
