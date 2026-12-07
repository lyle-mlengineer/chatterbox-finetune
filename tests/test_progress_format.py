"""Tests for the progress indicators: the driver's progress line and its ETA math."""

from __future__ import annotations

import re

from sheng_chatterbox.train import bar_glyphs, fmt_duration, format_progress


def test_zero_step_line_is_well_formed():
    line = format_progress(0, 600)
    assert line.startswith("[train] ")
    assert "0/600" in line
    assert "0%" in line
    assert "eta" not in line  # no rate yet, so no ETA


def test_midway_line_has_everything_a_watcher_needs():
    line = format_progress(320, 600, loss=1.8234, sec_per_step=4.21)
    assert "320/600" in line
    assert re.search(r"\b53%", line)
    assert "loss 1.8234" in line
    assert "4.21 s/step" in line
    assert "eta " in line


def test_bar_length_is_stable_and_proportional():
    full, empty = bar_glyphs()
    bar = lambda n, total: re.search(rf"[{re.escape(full + empty)}]+", format_progress(n, total)).group(0)
    assert len(bar(0, 100)) == 24
    assert len(bar(37, 100)) == 24
    assert bar(0, 100) == empty * 24
    assert bar(100, 100) == full * 24


def test_progress_clamps_out_of_range_steps():
    """A resume past the target must not draw a 130% bar."""
    line = format_progress(720, 600, loss=0.5)
    assert "600/600" in line
    assert "100%" in line
    assert "130%" not in line


def test_zero_total_does_not_divide_by_zero():
    assert "0/1" in format_progress(0, 0)


def test_eta_disappears_when_done():
    line = format_progress(600, 600, loss=0.4, sec_per_step=3.0)
    assert "eta 0s" in line


def test_fmt_duration_scales():
    assert fmt_duration(3) == "3s"
    assert fmt_duration(95) == "1m 35s"
    assert fmt_duration(3800) == "1h 03m"
    assert fmt_duration(None) == "?"
    assert fmt_duration(-5) == "?"


def test_ascii_fallback_when_the_console_cannot_encode_blocks(monkeypatch):
    import sheng_chatterbox.train as T

    class AsciiStdout:
        encoding = "ascii"

    monkeypatch.setattr(T.sys, "stdout", AsciiStdout())
    monkeypatch.setattr(T, "_BAR_CACHE", None)
    assert bar_glyphs() == ("#", ".")
