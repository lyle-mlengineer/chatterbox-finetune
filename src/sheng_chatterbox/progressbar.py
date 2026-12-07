"""Progress bars in one place, so every stage reports the same way.

Three rules this module enforces:

* **Never crash for a progress bar.** tqdm missing, a closed stdout, an exotic
  terminal - all of it falls back to the plain iterable.
* **One switch.** ``SHENG_NO_PROGRESS=1`` turns every bar off (log files, CI, cron);
  ``SHENG_PROGRESS=1`` forces them on (a notebook that pipes stdout is not a TTY, but
  you still want to see something).
* **Quiet when piped.** A redirected stream cannot redraw a line, so the refresh
  interval goes up instead of printing hundreds of bars.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Iterable

TRUTHY = {"1", "true", "yes", "on"}


def enabled(default: bool = True) -> bool:
    """Are bars wanted here? Env override wins, then the stream type."""
    if os.environ.get("SHENG_NO_PROGRESS", "").lower() in TRUTHY:
        return False
    if os.environ.get("SHENG_PROGRESS", "").lower() in TRUTHY:
        return True
    try:
        return default and bool(sys.stderr.isatty())
    except (AttributeError, ValueError):
        return False


def progress_iter(iterable: Iterable, *, desc: str, total: int | None = None,
                  leave: bool = False, enabled_flag: bool | None = None) -> Iterable:
    """Iterate with a progress bar, or without one - never an error either way."""
    if not (enabled() if enabled_flag is None else enabled_flag):
        return iterable
    try:
        from tqdm.auto import tqdm

        return tqdm(
            iterable,
            desc=desc,
            total=total,
            leave=leave,
            dynamic_ncols=True,
            mininterval=0.5 if _is_tty() else 5.0,
        )
    except Exception:  # noqa: BLE001 - bars are a nicety, not a dependency
        return iterable


def step_bar(total: int, *, desc: str, initial: int = 0, enabled_flag: bool | None = None) -> Any:
    """A manual ``.update(1)`` bar (used by the training loop), or None."""
    if total <= 0 or not (enabled() if enabled_flag is None else enabled_flag):
        return None
    try:
        from tqdm.auto import tqdm

        return tqdm(
            total=total,
            initial=initial,
            desc=desc,
            unit="step",
            dynamic_ncols=True,
            leave=True,
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
                       "[{elapsed}<{remaining}, {rate_fmt}]{postfix}",
        )
    except Exception:  # noqa: BLE001
        return None


def _is_tty() -> bool:
    try:
        return bool(sys.stderr.isatty())
    except (AttributeError, ValueError):
        return False
