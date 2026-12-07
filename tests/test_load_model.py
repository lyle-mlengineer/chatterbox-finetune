"""Regression test for the exact error that broke a Colab run:

    TypeError: ChatterboxMultilingualTTS.from_local() got an unexpected keyword argument 't3_model'

`train_t3.load_model()` must work on a wheel whose `from_local` only takes
``(ckpt_dir, device)`` (PyPI 0.1.7) *and* on one that accepts ``t3_model=``.
The stub supplies the `ve` / `s3gen` / `t3` attributes load_model freezes.
"""

from __future__ import annotations

import argparse
import sys
import types

import pytest
import torch
from safetensors.torch import save_file

from sheng_chatterbox import loader, train_t3


class FakeT3(torch.nn.Module):
    def __init__(self, vocab: int = 8, dim: int = 4):
        super().__init__()
        self.text_emb = torch.nn.Embedding(vocab, dim)
        self.text_head = torch.nn.Linear(dim, vocab, bias=False)


class FakeModel:
    def __init__(self):
        self.t3 = FakeT3()
        self.ve = torch.nn.Linear(2, 2)
        self.s3gen = torch.nn.Linear(2, 2)
        self.t3_file = None


@pytest.fixture()
def stub(monkeypatch):
    def install(accepts_kwarg: bool):
        pkg = types.ModuleType("chatterbox")
        mtl = types.ModuleType("chatterbox.mtl_tts")
        eng = types.ModuleType("chatterbox.tts")

        if accepts_kwarg:

            class Multilingual:
                @classmethod
                def from_local(cls, ckpt_dir, device, t3_model=None):
                    m = FakeModel()
                    m.t3_file = t3_model
                    return m

        else:

            class Multilingual:
                @classmethod
                def from_local(cls, ckpt_dir, device):
                    m = FakeModel()
                    m.t3_file = None  # always the base T3, like 0.1.7
                    return m

        class English:
            @classmethod
            def from_local(cls, ckpt_dir, device):
                return FakeModel()

        mtl.ChatterboxMultilingualTTS = Multilingual
        eng.ChatterboxTTS = English
        pkg.mtl_tts = mtl
        pkg.tts = eng
        monkeypatch.setitem(sys.modules, "chatterbox", pkg)
        monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts", mtl)
        monkeypatch.setitem(sys.modules, "chatterbox.tts", eng)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    return install


@pytest.fixture()
def pretrained(tmp_path):
    d = tmp_path / "pretrained"
    d.mkdir()
    save_file(FakeT3().state_dict(), str(d / loader.BASE_T3))
    (d / "ve.pt").write_bytes(b"x")
    (d / "s3gen.pt").write_bytes(b"x")
    return d


def args_for(pretrained_dir):
    return argparse.Namespace(
        model_variant="mtl",
        pretrained_dir=str(pretrained_dir),
        base_t3=loader.BASE_T3,
        device="cpu",
    )


def test_load_model_on_wheel_without_t3_model_kwarg(stub, pretrained):
    """The reported bug: 0.1.7 has no t3_model= - loading must still work."""
    stub(accepts_kwarg=False)

    model = train_t3.load_model(args_for(pretrained))

    assert model.t3_file is None, "the fallback must not pass t3_model="
    # T3 is trainable, the frozen parts are not
    assert all(p.requires_grad for p in model.t3.parameters())
    assert not any(p.requires_grad for p in model.ve.parameters())
    assert not any(p.requires_grad for p in model.s3gen.parameters())
    assert model.t3.training and not model.ve.training and not model.s3gen.training


def test_load_model_on_wheel_with_t3_model_kwarg(stub, pretrained):
    stub(accepts_kwarg=True)

    model = train_t3.load_model(args_for(pretrained))

    assert model.t3_file == loader.BASE_T3


def test_load_model_english_variant(stub, pretrained):
    stub(accepts_kwarg=False)
    args = args_for(pretrained)
    args.model_variant = "english"

    model = train_t3.load_model(args)

    assert isinstance(model, FakeModel)
    assert all(p.requires_grad for p in model.t3.parameters())


def test_missing_base_t3_is_a_clear_error(stub, tmp_path):
    stub(accepts_kwarg=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="t3_mtl23ls_v2.safetensors"):
        train_t3.load_model(args_for(empty))
