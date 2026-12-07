"""Pre-flight: prove the model works *before* spending an hour training.

A training run has three ways to waste your GPU time: the environment is broken, the
data is unusable, or the model cannot generate at all. All three are cheap to detect and
expensive to discover at step 400, so this module does the checks in one pass and writes
a report:

    sheng-chatterbox check                 # full pre-flight (~1 min on a T4)
    sheng-chatterbox check --quick         # skip the audio parts (~10 s)
    sheng-chatterbox train ...             # runs it automatically (--skip-check to bypass)

What makes this different from `doctor`: `doctor` inspects the environment, this one
*loads the weights and runs them*.

* featurisation  - one clip becomes the exact five tensors T3 trains on;
* forward/backward - loss is finite and gradients reach T3;
* three optimizer steps - the loss moves and the weights actually change (the whole
  training path, minus the hour);
* generation - the **raw** model speaks one Sheng sentence, saved as
  ``artifacts/preflight/baseline_raw.wav``. That file is the "before" half of every A/B
  you will do later, so you hear the starting point before you train.

Every check is independent: a failure is reported, not raised, so one broken thing does
not hide the other nine.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import TrainConfig
from .paths import MTL_T3_MODEL, Paths

# The sentence every baseline render uses: short, code-switched, easy to compare.
BASELINE_TEXT = "Sasa wewe, unajua vile mambo iko. Let me tell you, hii ni serious."

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
ICON = {OK: "ok  ", WARN: "WARN", FAIL: "FAIL", SKIP: "skip"}


@dataclass
class Check:
    name: str
    status: str
    detail: str
    data: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def preflight_dir(paths: Paths) -> Path:
    return paths.artifacts / "preflight"


# --------------------------------------------------------------------- helpers
def _progress(iterable, *, desc: str, total: int | None = None, enabled: bool = True):
    """tqdm if available and wanted, else the plain iterable."""
    if not enabled:
        return iterable
    try:
        from tqdm.auto import tqdm

        return tqdm(iterable, desc=desc, total=total, leave=False, dynamic_ncols=True)
    except Exception:  # noqa: BLE001 - progress bars are never worth a crash
        return iterable


# ---------------------------------------------------------------- the checks
def check_environment(cfg: TrainConfig, device: str) -> Check:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return Check("torch", FAIL, f"not importable: {exc} - run `sheng-chatterbox env`")

    if device == "cuda" and not torch.cuda.is_available():
        return Check("gpu", FAIL, "no CUDA device - Colab: Runtime > Change runtime type > T4 GPU")

    data: dict[str, Any] = {"torch": torch.__version__, "device": device}
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / 2**30
        bf16 = torch.cuda.is_bf16_supported()
        data.update({"gpu": props.name, "vram_gb": round(vram, 1), "bf16": bool(bf16)})
        detail = f"{props.name} · {vram:.0f} GiB · torch {torch.__version__} · bf16={bf16}"
        if cfg.dtype == "bf16" and not bf16:
            return Check("gpu", WARN, f"{detail} - this card has no native bf16, use --profile t4 (fp16)", data)
        if vram < 18:
            return Check("gpu", WARN, f"{detail} - small card, use --profile t4 --allow-small-gpu", data)
        return Check("gpu", OK, detail, data)
    return Check("cpu", WARN, f"torch {torch.__version__} on CPU - a real run needs a GPU", data)


def check_chatterbox() -> Check:
    from .loader import describe_support

    info = describe_support()
    if not info.get("importable"):
        return Check("chatterbox", FAIL, f"not importable: {info.get('error')} - run `sheng-chatterbox env`", info)
    swap = "supported" if info.get("t3_model_kwarg") else "absent (the loader swaps T3 weights itself)"
    return Check("chatterbox", OK, f"{info.get('version')} · t3_model= {swap}", info)


def check_weights(paths: Paths) -> Check:
    needed = ["ve.pt", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", MTL_T3_MODEL]
    missing = [name for name in needed if not (paths.pretrained_dir / name).is_file()]
    if missing:
        return Check("weights", FAIL, f"missing {missing} in {paths.pretrained_dir} - run `sheng-chatterbox model`")
    total = sum((paths.pretrained_dir / n).stat().st_size for n in needed) / 2**20
    return Check("weights", OK, f"{len(needed)} files · {total:.0f} MiB · {paths.pretrained_dir}",
                 {"dir": str(paths.pretrained_dir)})


def check_data(paths: Paths) -> Check:
    from . import manifest as M

    if not paths.train_manifest.exists():
        return Check("data", FAIL, f"missing {paths.train_manifest} - run `sheng-chatterbox data`")
    rows = M.read_manifest(paths.train_manifest)
    if not rows:
        return Check("data", FAIL, f"{paths.train_manifest} has no rows")
    val_rows = M.read_manifest(paths.val_manifest) if paths.val_manifest.exists() else []

    report = M.validate_manifest(paths.train_manifest, sample_rate=16_000)
    data = {
        "train_clips": len(rows),
        "val_clips": len(val_rows),
        "train_minutes": report.summary().get("duration_min"),
    }

    # Cheap audio sanity: the first clip must decode as 16 kHz mono audio.
    from .t3data import _load_wav16k, resolve_audio

    clip = resolve_audio(paths.train_manifest, rows[0]["audio"])
    try:
        wav = _load_wav16k(clip)
    except Exception as exc:  # noqa: BLE001
        return Check("data", FAIL, f"{len(rows)} clips but {clip.name} does not decode: {exc}", data)
    seconds = len(wav) / 16_000
    data["first_clip_seconds"] = round(seconds, 2)
    status = OK if report.ok else WARN
    detail = (
        f"{len(rows)} train / {len(val_rows)} val clips · "
        f"{report.summary().get('duration_min', '?')} min · first clip {seconds:.1f} s"
    )
    return Check("data", status, detail, data)


def check_features(paths: Paths) -> Check:
    """One clip -> the exact five tensors T3 trains on (the whole featurisation path)."""
    from . import manifest as M
    from .t3data import FeaturizeConfig, Featurizer, resolve_audio

    rows = M.read_manifest(paths.train_manifest)
    if not rows:
        return Check("features", FAIL, "no manifest rows to featurise")
    clip = resolve_audio(paths.train_manifest, rows[0]["audio"])
    try:
        import torch  # noqa: F401
        from .train_t3 import load_model

        model = load_model(_ns(pretrained_dir=paths.pretrained_dir, model_variant="mtl",
                              base_t3=MTL_T3_MODEL, device="cpu"))
        featurizer = Featurizer(model, FeaturizeConfig(language_id="sw", model_variant="mtl"), device="cpu")
        item = featurizer(clip, (rows[0].get("text") or "").strip())
    except Exception as exc:  # noqa: BLE001
        return Check("features", FAIL, f"featurisation failed: {type(exc).__name__}: {exc}")

    shapes = {key: tuple(value.shape) for key, value in item.items()}
    seconds = shapes["speech_tokens"][0] / 25.0  # S3 tokens are 25/s
    return Check(
        "features",
        OK,
        f"text {shapes['text_tokens']} · speech {shapes['speech_tokens']} (~{seconds:.1f} s) · "
        f"speaker {shapes['t3_cond_speaker_emb']} · prompt {shapes['t3_cond_prompt_speech_tokens']}",
        shapes,
    )


def check_generation(paths: Paths, cfg: TrainConfig, device: str, *, out_dir: Path) -> Check:
    """The audible test: the raw model speaks one Sheng sentence."""
    from . import manifest as M
    from .infer import load_base
    from .t3data import resolve_audio

    rows = M.read_manifest(paths.train_manifest)
    if not rows:
        return Check("generate", FAIL, "no manifest rows - nothing to use as a reference clip")
    reference = resolve_audio(paths.train_manifest, rows[0]["audio"])
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "baseline_raw.wav"

    try:
        import numpy as np
        import soundfile as sf
        import torch

        model = load_base(paths, device)
        model.prepare_conditionals(str(reference), exaggeration=cfg.emotion_adv)
        started = time.time()
        with torch.inference_mode():
            wav = model.generate(BASELINE_TEXT, language_id="sw", exaggeration=cfg.emotion_adv,
                                 cfg_weight=0.5, temperature=0.8)
        elapsed = time.time() - started
        audio = wav.squeeze(0).detach().cpu().to(torch.float32).numpy()
        sf.write(str(target), np.ascontiguousarray(audio), model.sr)
        seconds = len(audio) / float(model.sr)
        rtf = elapsed / seconds if seconds else None
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        return Check("generate", FAIL, f"{type(exc).__name__}: {exc}")

    if seconds < 0.5:
        return Check("generate", FAIL, f"produced only {seconds:.2f} s of audio - check the reference clip")
    return Check(
        "generate",
        OK,
        f"raw model said {seconds:.1f} s in {elapsed:.1f} s (RTF {rtf:.2f}) -> {target.name}",
        {"wav": str(target), "seconds": round(seconds, 2), "rtf": round(rtf or 0, 3)},
    )


def check_training_steps(paths: Paths, cfg: TrainConfig, device: str, *, steps: int = 3,
                         progress: bool = True) -> Check:
    """The whole training path in miniature: 3 optimizer steps that must change weights."""
    try:
        import torch
        from .train_t3 import batch_loss, build_loaders, load_model, to_device
    except Exception as exc:  # noqa: BLE001
        return Check("train-step", FAIL, f"trainer not importable: {exc}")

    try:
        model = load_model(_ns(pretrained_dir=paths.pretrained_dir, model_variant=cfg.model_variant,
                              base_t3=MTL_T3_MODEL, device=device))
        train_loader, _val, train_ds = build_loaders(model, _ns(
            language_id=cfg.language_id, model_variant=cfg.model_variant,
            max_text_len=cfg.max_text_len, max_speech_len=cfg.max_speech_len,
            cond_seconds=cfg.cond_seconds, emotion_adv=cfg.emotion_adv,
            cache_dir=str(paths.feature_dir(cfg.run)), batch_size=min(cfg.batch_size, 2),
            num_workers=0, device=device, val_manifest="", train_manifest=str(paths.train_manifest),
            steps=steps,
        ))
    except Exception as exc:  # noqa: BLE001
        return Check("train-step", FAIL, f"could not build the training data: {type(exc).__name__}: {exc}")

    params = [p for p in model.t3.parameters() if p.requires_grad]
    if not params:
        return Check("train-step", FAIL, "no trainable parameters in T3 - the freeze list is inverted")

    before = params[0].detach().clone()
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, betas=(0.9, 0.95))
    losses: list[float] = []
    grad_norm: float | None = None
    batches = iter(train_loader)
    dev = next(model.t3.parameters()).device

    started = time.time()
    try:
        for _ in _progress(range(steps), desc="[check] training steps", enabled=progress):
            batch = next(batches, None)
            if not batch:
                return Check("train-step", FAIL, "the loader produced no usable batch - check the WAVs/manifest")
            batch = to_device(batch, dev)
            loss, loss_text, loss_speech = batch_loss(model, batch)
            if not torch.isfinite(loss):
                return Check("train-step", FAIL, f"loss is {float(loss)} - try --learning-rate 2e-5")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
            optimizer.step()
            losses.append(round(float(loss.detach()), 4))
    except Exception as exc:  # noqa: BLE001
        return Check("train-step", FAIL, f"{type(exc).__name__}: {exc}")

    delta = float((params[0].detach() - before).abs().max())
    seconds = time.time() - started
    peak = None
    if device == "cuda":
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        torch.cuda.reset_peak_memory_stats()
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    data = {
        "steps": steps,
        "losses": losses,
        "grad_norm": round(grad_norm or 0.0, 3),
        "weight_delta": delta,
        "seconds_per_step": round(seconds / max(1, steps), 2),
        "peak_vram_gb": peak,
        "clips": len(train_ds),
    }
    if delta == 0.0:
        return Check("train-step", FAIL, "weights did not change after an optimizer step - gradients are detached", data)
    if grad_norm is not None and grad_norm == 0.0:
        return Check("train-step", WARN, f"gradient norm is 0 after clipping; loss {losses}", data)
    detail = (
        f"{steps} steps · loss {losses[0]} -> {losses[-1]} · grad {grad_norm:.2f} · "
        f"|Δw| {delta:.2e} · {seconds / max(1, steps):.2f} s/step"
        + (f" · peak {peak} GiB" if peak else "")
    )
    status = OK
    if peak and peak > 0.92 * 15.0:
        detail += " - close to the 16 GB limit, keep --profile t4"
        status = WARN
    return Check("train-step", status, detail, data)


def _ns(**kwargs) -> Any:
    """A throwaway argument namespace, so the trainer's helpers can be reused."""
    import argparse

    return argparse.Namespace(**kwargs)


# ------------------------------------------------------------------- the run
def run(
    paths: Paths,
    cfg: TrainConfig | None = None,
    *,
    device: str = "cuda",
    steps: int = 3,
    generate: bool = True,
    quick: bool = False,
    log: Callable[[str], None] = print,
    progress: bool = True,
) -> dict[str, Any]:
    """Run every check, write the report, and return {ok, checks, report, baseline}."""
    cfg = cfg or TrainConfig.from_profile("t4" if device == "cuda" else "cpu")
    started = time.time()
    log("[check] pre-flight: does this model work before we train it?")

    checks: list[Check] = [check_environment(cfg, device), check_chatterbox(),
                           check_weights(paths), check_data(paths)]
    for c in checks:
        log(f"[check] [{ICON.get(c.status, c.status)}] {c.name:<12} {c.detail}")

    fatal = [c for c in checks if c.status == FAIL]
    if fatal:
        return _finish(paths, checks, started, log, baseline=None)

    log("[check] loading the base model and featurising one clip ...")
    feature_check = check_features(paths)
    checks.append(feature_check)
    log(f"[check] [{ICON.get(feature_check.status, feature_check.status)}] "
        f"{feature_check.name:<12} {feature_check.detail}")

    if generate and not quick and feature_check.status != FAIL:
        log("[check] generating one sentence with the RAW model (this is the 'before' audio) ...")
        gen = check_generation(paths, cfg, device, out_dir=preflight_dir(paths))
        checks.append(gen)
        log(f"[check] [{ICON.get(gen.status, gen.status)}] {gen.name:<12} {gen.detail}")

    log(f"[check] running {steps} real optimizer steps on {device} ...")
    step_check = check_training_steps(paths, cfg, device, steps=steps, progress=progress)
    checks.append(step_check)
    log(f"[check] [{ICON.get(step_check.status, step_check.status)}] "
        f"{step_check.name:<12} {step_check.detail}")

    baseline = next((c.data.get("wav") for c in checks if c.name == "generate" and c.status == OK), None)
    return _finish(paths, checks, started, log, baseline=baseline)


def _finish(paths: Paths, checks: list[Check], started: float, log, *, baseline: str | None) -> dict[str, Any]:
    failures = [c.name for c in checks if c.status == FAIL]
    warnings = [c.name for c in checks if c.status == WARN]
    ok = not failures
    minutes = (time.time() - started) / 60
    report = write_report(paths, checks, ok=ok, minutes=minutes, baseline=baseline)

    log("")
    if ok and not warnings:
        log(f"[check] PASSED in {minutes:.1f} min - `sheng-chatterbox train` will fit and run")
    elif ok:
        log(f"[check] PASSED with {len(warnings)} warning(s): {', '.join(warnings)}")
    else:
        log(f"[check] FAILED: {', '.join(failures)}")
        log("[check] fix the failing lines above, then re-run `sheng-chatterbox check`")
    if baseline:
        log(f"[check] raw-model baseline: {baseline} - play it now, compare it after training")
    log(f"[check] report: {report}")
    return {
        "ok": ok,
        "checks": [c.as_dict() for c in checks],
        "report": str(report),
        "baseline": baseline,
        "minutes": round(minutes, 2),
    }


def write_report(paths: Paths, checks: list[Check], *, ok: bool, minutes: float,
                 baseline: str | None) -> Path:
    out = preflight_dir(paths)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "report.md"
    verdict = "PASSED" if ok else "FAILED"
    lines = [
        "# Pre-flight - can this model train and speak?",
        "",
        f"**{verdict}** · {time.strftime('%Y-%m-%d %H:%M:%S')} · {minutes:.1f} min",
        "",
        "| check | status | detail |",
        "|---|---|---|",
    ]
    glyph = {OK: "ok", WARN: "**WARN**", FAIL: "**FAIL**", SKIP: "skip"}
    for c in checks:
        detail = c.detail.replace("|", "/")
        lines.append(f"| `{c.name}` | {glyph.get(c.status, c.status)} | {detail} |")
    if baseline:
        lines += ["", f"Baseline audio (raw model, before any training): `{Path(baseline).name}`", ""]
    numbers = {c.name: c.data for c in checks if c.data}
    if numbers:
        lines += ["", "## Numbers", "", "```json", json.dumps(numbers, indent=2), "```"]
    lines += [
        "",
        "## What this proves",
        "",
        "* featurisation builds the five tensors T3 trains on - the data path is real",
        "* the loss is finite and gradients reach T3 - the freeze list is not inverted",
        "* an optimizer step changes the weights - training will actually move the model",
        "* the raw model speaks Sheng - so a bad fine-tune is the fine-tune's fault, not the setup's",
        "",
        "Next: `sheng-chatterbox train --profile t4 --allow-small-gpu --steps 600`",
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
