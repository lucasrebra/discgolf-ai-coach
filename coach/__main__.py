"""python -m coach outputs/throw_a outputs/throw_b --output outputs/entrenador.html"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from motion_engine.io import write_text_atomic

from .advice import load_rules
from .report import build_page


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="coach", description="Comments on analysed throws (experimental, unvalidated)")
    ap.add_argument("throws", nargs="+", type=Path, help="output directories of 'app.py analyze'")
    ap.add_argument("--output", type=Path, required=True, help="HTML file to write")
    args = ap.parse_args(argv)
    try:
        page = build_page(args.throws, load_rules())
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    write_text_atomic(args.output, page)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
