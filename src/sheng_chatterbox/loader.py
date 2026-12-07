"""Load a Chatterbox model from a local directory, whatever version of the wheel is installed.

Why this module exists
----------------------
`from_local()` grew a `t3_model=` argument at some point, and PyPI **0.1.7 does not have
it**: its signature is `from_local(cls, ckpt_dir, device)` and it hard-codes
`t3_mtl23ls_v2.safetensors`. Calling `from_local(dir, device, t3_model=...)` therefore
fails with

    TypeError: ChatterboxMultilingualTTS.from_local() got an unexpected keyword argument 't3_model'

That is a version problem, not a recipe problem, so this loader asks the installed class
what it supports and falls back to loading the model and copying the T3 weights in
afterwards. Both paths end in the same place: a model whose `t3` holds the weights in the
file you asked for.

    model = load_multilingual(model_dir, "cuda", t3_file="t3_cfg.safetensors")

The fallback also handles the two things that always go wrong when swapping T3 weights by
hand: a state dict wrapped as ``{"model": ...}``, and a vocabulary size that differs from
the base model (fixed by trimming or padding ``text_emb`` / ``text_head``).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

BASE_T3 = "t3_mtl23ls_v2.safetensors"
FINETUNED_T3 = "t3_cfg.safetensors"


def _accepted_kwargs(func) -> set[str]:
    try:
        return set(inspect.signature(func).parameters)
    except (TypeError, ValueError):  # C functions, mocks, exotic wrappers
        return set()


def _unwrap(state: dict[str, Any]) -> dict[str, Any]:
    """Some checkpoints save a wrapper: {"model": [state]} or {"state_dict": state}."""
    for key in ("model", "state_dict", "t3"):
        if key in state and isinstance(state[key], dict):
            return state[key]
        if key in state and isinstance(state[key], (list, tuple)) and state[key]:
            inner = state[key][0]
            if isinstance(inner, dict):
                return inner
    return state


def _match_vocab(state: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """Trim or pad text_emb / text_head so the vocabs agree (see the story in the docstring)."""
    import torch

    for key in ("text_emb.weight", "text_head.weight"):
        if key not in state or key not in target:
            continue
        src, dst = state[key], target[key]
        if src.shape == dst.shape:
            continue
        if src.shape[0] > dst.shape[0]:  # trim rows the base model does not have
            state[key] = src[: dst.shape[0]].contiguous()
        else:  # pad with the row mean: a neutral embedding beats zeros
            pad = dst.shape[0] - src.shape[0]
            filler = src.mean(dim=0, keepdim=True).repeat(pad, 1)
            state[key] = torch.cat([src, filler], dim=0).contiguous()
    return state


def load_t3_weights(model, path: str | Path, *, verbose: bool = False) -> None:
    """Copy a T3 safetensors file into ``model.t3``, fixing wrapped or mismatched state."""
    from safetensors.torch import load_file

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"T3 weights not found: {path}")
    state = _unwrap(load_file(str(path)))
    target = model.t3.state_dict()
    state = _match_vocab(state, target)

    missing = [k for k in target if k not in state]
    unexpected = [k for k in state if k not in target]
    if missing or unexpected:
        raise RuntimeError(
            f"{path.name} does not match this T3 architecture - "
            f"{len(missing)} missing / {len(unexpected)} unexpected keys. "
            f"First few: missing={missing[:3]} unexpected={unexpected[:3]}. "
            "Is this a T3 checkpoint from the multilingual model?"
        )
    model.t3.load_state_dict(state, strict=True)
    if verbose:
        print(f"[loader] T3 weights loaded from {path.name} ({len(state)} tensors)")


def load_multilingual(
    model_dir: str | Path,
    device: str = "cuda",
    t3_file: str = BASE_T3,
    *,
    verbose: bool = False,
):
    """``ChatterboxMultilingualTTS`` from a local dir, with the T3 file you asked for.

    Works on every chatterbox-tts release: if the installed ``from_local`` accepts
    ``t3_model`` it is used, otherwise the base model is loaded and the weights are copied.
    """
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    model_dir = Path(model_dir)
    requested = model_dir / t3_file
    if not requested.is_file():
        hint = (
            "Run `sheng-chatterbox model` to download the base model."
            if t3_file == BASE_T3
            else "Run `sheng-chatterbox export`, or point --model-dir at a directory "
            "that holds both T3 files."
        )
        raise FileNotFoundError(f"{requested} is missing. {hint}")

    supports_kwarg = "t3_model" in _accepted_kwargs(ChatterboxMultilingualTTS.from_local)
    if supports_kwarg:
        model = ChatterboxMultilingualTTS.from_local(str(model_dir), device, t3_model=t3_file)
        if verbose:
            print(f"[loader] from_local(..., t3_model={t3_file!r}) on {device}")
        return model

    # Older wheels (0.1.7 on PyPI) always load the base T3, so load it and swap after.
    model = ChatterboxMultilingualTTS.from_local(str(model_dir), device)
    if t3_file != BASE_T3:
        load_t3_weights(model, requested, verbose=verbose)
    elif verbose:
        print(f"[loader] from_local() base model on {device} (no t3_model= support)")
    return model


def load_english(model_dir: str | Path, device: str = "cuda", *, verbose: bool = False):
    """The English-only ChatterboxTTS (no multilingual tokenizer)."""
    from chatterbox.tts import ChatterboxTTS

    model = ChatterboxTTS.from_local(str(model_dir), device)
    if verbose:
        print(f"[loader] English ChatterboxTTS on {device}")
    return model


def describe_support() -> dict[str, Any]:
    """What the installed chatterbox build supports - used by `doctor` and /health."""
    info: dict[str, Any] = {"version": None, "t3_model_kwarg": False, "importable": False}
    try:
        import chatterbox

        info["version"] = getattr(chatterbox, "__version__", "unknown")
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        info["importable"] = True
        info["t3_model_kwarg"] = "t3_model" in _accepted_kwargs(ChatterboxMultilingualTTS.from_local)
    except Exception as exc:  # noqa: BLE001 - not installed yet is a normal state
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info
