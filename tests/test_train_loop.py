"""Integration test of the training loop with a stub model.

Covers what released the loop: the step counter, checkpoint writing, the warm-up
featurisation call, and that the loop runs with progress disabled (a redirected Colab
log must not fill up with bar frames).
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import torch

from sheng_chatterbox import train_t3


class FakeT3(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    def loss(self, *, t3_cond, text_tokens, text_token_lens, speech_tokens, speech_token_lens):
        # a differentiable loss: the loop must actually propagate through it
        anchor = self.proj.weight.sum()
        loss_speech = (speech_tokens.float().mean() * 0.0 + 1.0) * anchor
        loss_text = loss_speech * 0.5
        return loss_text, loss_speech


class FakeModel:
    def __init__(self):
        self.t3 = FakeT3()
        self.ve = torch.nn.Linear(2, 2)
        self.s3gen = torch.nn.Linear(2, 2)


def _batch(size: int = 2) -> dict[str, torch.Tensor]:
    return {
        "text_tokens": torch.ones(size, 6, dtype=torch.long),
        "text_token_lens": torch.full((size,), 6, dtype=torch.long),
        "speech_tokens": torch.ones(size, 8, dtype=torch.long),
        "speech_token_lens": torch.full((size,), 8, dtype=torch.long),
        "t3_cond_speaker_emb": torch.zeros(size, 4),
        "t3_cond_prompt_speech_tokens": torch.zeros(size, 3, dtype=torch.long),
        "t3_cond_emotion_adv": torch.full((size, 1, 1), 0.5),
    }


@pytest.fixture()
def stubbed(monkeypatch):
    """Stub the heavy imports: chatterbox's T3Cond, the loader, the data pipeline."""
    cond = types.ModuleType("chatterbox.models.t3.modules.cond_enc")

    class T3Cond:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def to(self, device=None):
            return self

    cond.T3Cond = T3Cond
    for name in ("chatterbox", "chatterbox.models", "chatterbox.models.t3", "chatterbox.models.t3.modules"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "chatterbox.models.t3.modules.cond_enc", cond)

    calls = {"warm": 0}
    model = FakeModel()
    monkeypatch.setattr(train_t3, "load_model", lambda args: model)

    class FakeDataset(list):
        failures: list[str] = []

    dataset = FakeDataset([1, 2, 3, 4])
    loader = [(_batch(), _batch())]  # one batch per __iter__ cycle

    def fake_loaders(model_, args):
        return iter(lambda: _batch(), None), None, dataset

    monkeypatch.setattr(train_t3, "build_loaders", fake_loaders)

    def fake_warm(ds, **kwargs):
        calls["warm"] += 1
        return len(ds), len(ds)

    monkeypatch.setattr(train_t3, "warm_cache", fake_warm)
    return {"calls": calls, "model": model}


def _args(tmp_path, *extra):
    argv = [
        "--train-manifest", str(tmp_path / "train.jsonl"),
        "--pretrained-dir", str(tmp_path / "pretrained"),
        "--save-dir", str(tmp_path / "ckpt"),
        "--steps", "2",
        "--batch-size", "2",
        "--grad-accum", "1",       # one micro-batch = one optimizer step, so step 1 logs
        "--save-interval", "1",
        "--log-interval", "1",
        "--valid-interval", "0",
        "--cache-dir", str(tmp_path / "cache"),
        "--dtype", "fp32",
        "--device", "cpu",
        "--progress", "off",
        "--seed", "7",
        *extra,
    ]
    return train_t3.build_parser().parse_args(argv)


def test_loop_writes_checkpoints_and_calls_warm_cache(stubbed, tmp_path, capsys):
    args = _args(tmp_path)
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    summary = train_t3.train(args)

    assert summary["step"] == 2
    assert stubbed["calls"]["warm"] == 1, "the cached-features warm-up must run before step 1"

    ckpt = tmp_path / "ckpt" / "step_0000002"
    assert (ckpt / "t3_cfg.safetensors").is_file()
    meta = json.loads((ckpt / "training_state.json").read_text(encoding="utf-8"))
    assert meta["step"] == 2
    assert meta["run"] == "sheng_t3"
    assert (tmp_path / "ckpt" / "latest" / "t3_cfg.safetensors").is_file()

    out = capsys.readouterr().out
    assert "step=0000001" in out
    assert "trainable params" in out


def test_progress_off_means_no_bar(stubbed, tmp_path):
    args = _args(tmp_path)
    assert train_t3._want_progress(args) is False
    assert train_t3._make_bar(args, start=0) is None


def test_progress_on_builds_a_bar_when_tqdm_is_available(stubbed, tmp_path):
    pytest.importorskip("tqdm")
    args = _args(tmp_path, "--progress", "on")
    bar = train_t3._make_bar(args, start=0)
    assert bar is not None and bar.total == args.steps
    bar.update(1)
    bar.close()


def test_resume_restores_the_step_counter(stubbed, tmp_path):
    from safetensors.torch import save_file

    args = _args(tmp_path)
    ckpt = tmp_path / "ckpt" / "step_0000001"
    ckpt.mkdir(parents=True)
    save_file({k: v.clone() for k, v in stubbed["model"].t3.state_dict().items()},
              str(ckpt / "t3_cfg.safetensors"))
    (ckpt / "training_state.json").write_text(json.dumps({"step": 1}), encoding="utf-8")
    latest = tmp_path / "ckpt" / "latest"
    latest.mkdir()
    (latest / "t3_cfg.safetensors").write_bytes((ckpt / "t3_cfg.safetensors").read_bytes())
    (latest / "training_state.json").write_text(json.dumps({"step": 1}), encoding="utf-8")

    summary = train_t3.train(args)

    # 2 steps total, resumed at 1: the loop must not restart from zero
    assert summary["step"] == 2
