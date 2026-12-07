"""Tests for the version-tolerant loader.

The bug this guards against is real and cost a Colab run:

    TypeError: ChatterboxMultilingualTTS.from_local() got an unexpected keyword
    argument 't3_model'

PyPI's chatterbox-tts 0.1.7 has `from_local(cls, ckpt_dir, device)`; later wheels added
`t3_model=`. The stub below reproduces both signatures, so the fallback path is tested
without downloading 2 GB of weights.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch
from safetensors.torch import load_file, save_file

from sheng_chatterbox import loader


class FakeT3(torch.nn.Module):
    """Just enough of T3's shape to exercise vocab trimming/padding."""

    def __init__(self, vocab: int = 10, dim: int = 4):
        super().__init__()
        self.text_emb = torch.nn.Embedding(vocab, dim)
        self.text_head = torch.nn.Linear(dim, vocab, bias=False)


class FakeModel:
    def __init__(self, vocab: int = 10):
        self.t3 = FakeT3(vocab)
        self.loaded = None


@pytest.fixture()
def stub_chatterbox(monkeypatch):
    """Install a fake `chatterbox` package whose from_local has a chosen signature."""

    def install(accepts_kwarg: bool):
        pkg = types.ModuleType("chatterbox")
        mtl = types.ModuleType("chatterbox.mtl_tts")

        if accepts_kwarg:

            class ChatterboxMultilingualTTS:
                @classmethod
                def from_local(cls, ckpt_dir, device, t3_model=None):
                    model = FakeModel()
                    model.loaded = t3_model
                    return model

        else:

            class ChatterboxMultilingualTTS:
                @classmethod
                def from_local(cls, ckpt_dir, device):  # the 0.1.7 signature
                    model = FakeModel()
                    model.loaded = None
                    return model

        mtl.ChatterboxMultilingualTTS = ChatterboxMultilingualTTS
        pkg.mtl_tts = mtl
        monkeypatch.setitem(sys.modules, "chatterbox", pkg)
        monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts", mtl)
        return ChatterboxMultilingualTTS

    return install


@pytest.fixture()
def model_dir(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    (d / loader.BASE_T3).write_bytes(b"")
    return d


def _write_t3(path, vocab=10, dim=4, wrapped=False, seed=0):
    torch.manual_seed(seed)
    t3 = FakeT3(vocab, dim)
    state = t3.state_dict()
    if wrapped:
        save_file({"model": state}, str(path)) if False else None
        from safetensors.torch import save_file as _save

        _save({"model.0": state}, str(path))  # placeholder shape, replaced below
    save_file(state, str(path))
    return t3


def test_old_wheel_without_t3_model_kwarg_swaps_weights(stub_chatterbox, model_dir):
    """0.1.7 signature: load the base model, then copy the fine-tuned T3 in."""
    stub_chatterbox(accepts_kwarg=False)
    ft = model_dir / loader.FINETUNED_T3
    source = _write_t3(ft, seed=1)

    model = loader.load_multilingual(model_dir, "cpu", loader.FINETUNED_T3)

    assert model.loaded is None, "the fallback must not pass t3_model="
    for key, value in source.state_dict().items():
        assert torch.allclose(model.t3.state_dict()[key], value), f"{key} was not swapped in"


def test_new_wheel_uses_the_kwarg(stub_chatterbox, model_dir):
    stub_chatterbox(accepts_kwarg=True)
    _write_t3(model_dir / loader.FINETUNED_T3)

    model = loader.load_multilingual(model_dir, "cpu", loader.FINETUNED_T3)

    assert model.loaded == loader.FINETUNED_T3


def test_base_file_needs_no_swap_on_old_wheel(stub_chatterbox, model_dir):
    stub_chatterbox(accepts_kwarg=False)
    model = loader.load_multilingual(model_dir, "cpu", loader.BASE_T3)
    assert model.loaded is None


def test_missing_finetuned_file_raises(stub_chatterbox, model_dir):
    stub_chatterbox(accepts_kwarg=False)
    with pytest.raises(FileNotFoundError, match="t3_cfg.safetensors"):
        loader.load_multilingual(model_dir, "cpu", loader.FINETUNED_T3)


def test_larger_vocab_is_trimmed():
    model = FakeModel(vocab=10)
    wide = FakeT3(vocab=14)
    state = {k: v.clone() for k, v in wide.state_dict().items()}
    fixed = loader._match_vocab(state, model.t3.state_dict())
    assert fixed["text_emb.weight"].shape == (10, 4)
    assert fixed["text_head.weight"].shape == (10, 4)


def test_smaller_vocab_is_padded_with_row_mean():
    model = FakeModel(vocab=10)
    narrow = FakeT3(vocab=6)
    state = {k: v.clone() for k, v in narrow.state_dict().items()}
    fixed = loader._match_vocab(state, model.t3.state_dict())
    assert fixed["text_emb.weight"].shape == (10, 4)
    # padding rows are the mean of the source rows, not zeros
    mean_row = narrow.text_emb.weight.mean(dim=0)
    assert torch.allclose(fixed["text_emb.weight"][-1], mean_row, atol=1e-6)


def test_wrapped_state_dict_is_unwrapped():
    inner = {"text_emb.weight": torch.zeros(10, 4)}
    assert loader._unwrap({"model": [inner]}) is inner
    assert loader._unwrap({"state_dict": inner}) is inner
    assert loader._unwrap(inner) is inner


def test_architecture_mismatch_fails_loudly(tmp_path):
    class Wrong(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.something_else = torch.nn.Linear(2, 2)

    path = tmp_path / "wrong.safetensors"
    save_file(Wrong().state_dict(), str(path))
    model = FakeModel()
    with pytest.raises(RuntimeError, match="does not match this T3 architecture"):
        loader.load_t3_weights(model, path)


def test_describe_support_reports_the_signature(stub_chatterbox):
    stub_chatterbox(accepts_kwarg=False)
    info = loader.describe_support()
    assert info["importable"] is True
    assert info["t3_model_kwarg"] is False
