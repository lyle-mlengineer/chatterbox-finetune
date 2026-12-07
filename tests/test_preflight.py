"""Tests for the pre-flight check: the thing that runs before an hour of training.

No weights and no GPU here: each check is exercised on its own, and `run()` is tested
with the heavy checks stubbed, so the orchestration (verdict, report, baseline wiring,
short-circuit on fatal environment problems) is what gets verified.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sheng_chatterbox import preflight as P
from sheng_chatterbox.config import TrainConfig
from sheng_chatterbox.paths import MTL_T3_MODEL, Paths


@pytest.fixture()
def paths(tmp_path):
    p = Paths(tmp_path / "art")
    p.ensure()
    return p


def _check(name="x", status=P.OK, detail="fine", data=None):
    return P.Check(name, status, detail, data or {})


# --------------------------------------------------------------------- units
def test_check_weights_reports_what_is_missing(paths):
    result = P.check_weights(paths)
    assert result.status == P.FAIL
    assert "sheng-chatterbox model" in result.detail


def test_check_weights_passes_when_files_exist(paths):
    for name in ("ve.pt", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", MTL_T3_MODEL):
        (paths.pretrained_dir / name).write_bytes(b"x" * 1024)
    result = P.check_weights(paths)
    assert result.status == P.OK
    assert "4 files" in result.detail


def test_check_data_fails_without_manifest(paths):
    result = P.check_data(paths)
    assert result.status == P.FAIL
    assert "sheng-chatterbox data" in result.detail


def test_check_data_reads_clips_and_decodes_one(paths, monkeypatch):
    import numpy as np
    import soundfile as sf

    from sheng_chatterbox import manifest as M

    paths.wav_dir.mkdir(parents=True, exist_ok=True)
    wav = paths.wav_dir / "abel_0000.wav"
    # a real 2 s 16 kHz mono clip, so the manifest validation reports a duration
    sf.write(str(wav), np.zeros(32_000, dtype="float32"), 16_000, subtype="PCM_16")
    M.write_manifest(paths.train_manifest, [{"audio": str(wav), "text": "sasa wewe"}])
    monkeypatch.setattr("sheng_chatterbox.t3data._load_wav16k", lambda path: [0.0] * 32_000)

    result = P.check_data(paths)

    assert result.status == P.OK, result.detail
    assert result.data["train_clips"] == 1
    assert result.data["first_clip_seconds"] == 2.0


def test_check_data_isolates_a_broken_clip(paths, monkeypatch):
    from sheng_chatterbox import manifest as M

    wav = paths.wav_dir / "bad.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    wav.write_bytes(b"x")
    M.write_manifest(paths.train_manifest, [{"audio": str(wav), "text": "sasa"}])

    def boom(_path):
        raise RuntimeError("not audio")

    monkeypatch.setattr("sheng_chatterbox.t3data._load_wav16k", boom)
    result = P.check_data(paths)
    assert result.status == P.FAIL
    assert "does not decode" in result.detail


def test_check_environment_reports_missing_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = P.check_environment(TrainConfig.from_profile("l4"), "cuda")
    assert result.status == P.FAIL
    assert "T4 GPU" in result.detail


def test_check_training_steps_says_the_freeze_list_is_inverted(monkeypatch, paths):
    class NoParams:
        def parameters(self):
            return iter(())

    class FakeModel:
        t3 = NoParams()

    monkeypatch.setattr("sheng_chatterbox.train_t3.load_model", lambda args: FakeModel())
    monkeypatch.setattr("sheng_chatterbox.train_t3.build_loaders", lambda model, args: ([], None, []))
    monkeypatch.setattr(P, "_progress", lambda it, **kw: it)

    result = P.check_training_steps(paths, TrainConfig.from_profile("cpu"), "cpu", steps=1)
    assert result.status == P.FAIL
    assert "freeze list" in result.detail


# ----------------------------------------------------------------- verdicts
def test_run_short_circuits_when_the_environment_is_broken(paths):
    seen: list[str] = []
    result = P.run(paths, TrainConfig.from_profile("cpu"), device="cpu", quick=True, log=seen.append)

    assert result["ok"] is False
    assert any("FAILED" in line for line in seen)
    assert Path(result["report"]).is_file()
    # the slow checks never ran
    assert not any(c["name"] in {"features", "generate", "train-step"} for c in result["checks"])


def test_run_passes_and_records_the_baseline(monkeypatch, paths):
    monkeypatch.setattr(P, "check_environment", lambda cfg, dev: _check("gpu", P.OK, "T4"))
    monkeypatch.setattr(P, "check_chatterbox", lambda: _check("chatterbox", P.OK, "0.1.7"))
    monkeypatch.setattr(P, "check_weights", lambda p: _check("weights", P.OK, "4 files"))
    monkeypatch.setattr(P, "check_data", lambda p: _check("data", P.OK, "38 clips"))
    monkeypatch.setattr(P, "check_features", lambda p: _check("features", P.OK, "shapes"))
    monkeypatch.setattr(
        P, "check_generation",
        lambda p, cfg, dev, out_dir: _check("generate", P.OK, "1.8 s", {"wav": "baseline_raw.wav"}),
    )
    monkeypatch.setattr(P, "check_training_steps", lambda *a, **k: _check("train-step", P.OK, "3 steps"))

    result = P.run(paths, TrainConfig.from_profile("t4"), log=lambda _m: None)

    assert result["ok"] is True
    assert result["baseline"] == "baseline_raw.wav"
    assert [c["name"] for c in result["checks"]] == [
        "gpu", "chatterbox", "weights", "data", "features", "generate", "train-step",
    ]
    report = Path(result["report"]).read_text(encoding="utf-8")
    assert "**PASSED**" in report
    assert "baseline_raw.wav" in report


def test_warnings_do_not_block_training(monkeypatch, paths):
    monkeypatch.setattr(P, "check_environment", lambda cfg, dev: _check("gpu", P.WARN, "small card"))
    monkeypatch.setattr(P, "check_chatterbox", lambda: _check("chatterbox", P.OK, "ok"))
    monkeypatch.setattr(P, "check_weights", lambda p: _check("weights", P.OK, "ok"))
    monkeypatch.setattr(P, "check_data", lambda p: _check("data", P.OK, "ok"))
    monkeypatch.setattr(P, "check_features", lambda p: _check("features", P.WARN, "slow"))
    monkeypatch.setattr(P, "check_training_steps", lambda *a, **k: _check("train-step", P.OK, "ok"))

    result = P.run(paths, TrainConfig.from_profile("t4"), generate=False, log=lambda _m: None)
    assert result["ok"] is True


def test_report_renders_statuses_and_escapes_pipes(paths):
    checks = [
        _check("gpu", P.OK, "T4 16 GiB"),
        _check("data", P.WARN, "38 clips | 21 min"),
        _check("train-step", P.FAIL, "weights did not change"),
    ]
    report = P.write_report(paths, checks, ok=False, minutes=1.5, baseline=None)
    text = report.read_text(encoding="utf-8")

    assert "**FAILED**" in text
    assert "| `gpu` | ok |" in text
    assert "| `data` | **WARN** |" in text
    assert "38 clips / 21 min" in text, "pipes must not break the markdown table"
    assert "weights did not change" in text
    assert text.count("| `") == 3
