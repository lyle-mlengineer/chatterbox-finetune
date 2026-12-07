"""Assemble both halves into one deck and save.

    python slides/deck_slides.py          # -> slides/chatterbox-sheng-deck.pptx
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_deck import Deck  # noqa: E402
from deck_part1 import build_part1  # noqa: E402
from deck_part2 import build_part2  # noqa: E402


def build() -> Path:
    d = Deck()
    build_part1(d)
    build_part2(d)
    return d.save()


if __name__ == "__main__":
    path = build()
    from pptx import Presentation

    prs = Presentation(str(path))
    print(f"wrote {path}  ({len(prs.slides)} slides, {path.stat().st_size / 1024:.0f} KiB)")
