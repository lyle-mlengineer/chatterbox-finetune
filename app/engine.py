"""One engine, two voices: the raw Chatterbox T3 and the Sheng fine-tune.

Both variants live in the *same* model directory (``export`` writes it):

    <model_dir>/t3_mtl23ls_v2.safetensors   <- the original weights (raw)
    <model_dir>/t3_cfg.safetensors          <- the fine-tuned T3 (Sheng)
    <model_dir>/ve.pt, s3gen.pt, ...        <- shared and frozen

``sheng_chatterbox.loader.load_multilingual(dir, device, <file>)`` picks the T3 by file
name, so switching voice is switching a file name - and it works on wheels that predate
the ``t3_model=`` argument. Only one T3 is
kept in memory at a time: on a 16 GB T4 two 0.5B models plus the vocoder and the
KV cache is where the process dies.

Nothing here imports torch at module import time - the UI and the CLI must be
able to show a friendly error instead of a traceback on a cold VM.
"""

from __future__ import annotations

import gc
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Work from a plain checkout too: `src/` is only on the path automatically once the
# package is installed (`pip install -e .`), which Colab and Modal both do.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

BASE_T3 = "t3_mtl23ls_v2.safetensors"
FINETUNED_T3 = "t3_cfg.safetensors"

# Swahili is the matrix language of Sheng; English words ride inside it.
LANGUAGE_CHOICES = {
    "Sheng / Swahili (sw)": "sw",
    "English (en)": "en",
}

# Short, spoken prompts that show what the fine-tune is supposed to change.
DEMO_PROMPTS: list[tuple[str, str]] = [
    ("Sheng, casual", "Sasa wewe, unajua vile mambo iko. Let me tell you, hii ni serious."),
    ("Swahili", "Nilikuwa naenda kwa duka jana, nikapata rafiki yangu wa zamani."),
    ("Code-switch", "Honestly speaking, hiyo meeting ilikuwa too long, but the budget is okay."),
    ("Unseen words", "Wakati wa kubadilisha passport, lazima ulete documents zote mpya."),
    ("Long form", (
        "Habari yako? Leo nataka kukuambia story ya kazi. I was working at the shop, "
        "na customer mmoja alikuja na shida. Tulikaa chini tukazungumza, and finally "
        "tukapata solution. That is why I love this job."
    )),
]


@dataclass
class Settings:
    """Inference knobs, defaulted to the values the fine-tune was trained with."""

    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    temperature: float = 0.8
    language_id: str = "sw"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Settings":
        def num(key: str, default: float, lo: float, hi: float) -> float:
            try:
                return min(hi, max(lo, float(raw.get(key, default))))
            except (TypeError, ValueError):
                return default

        lang = str(raw.get("language_id") or "sw")
        return cls(
            exaggeration=num("exaggeration", 0.5, 0.0, 2.0),
            cfg_weight=num("cfg_weight", 0.5, 0.0, 1.0),
            temperature=num("temperature", 0.8, 0.05, 1.5),
            language_id=lang if lang in ("sw", "en") else "sw",
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "exaggeration": self.exaggeration,
            "cfg_weight": self.cfg_weight,
            "temperature": self.temperature,
            "language_id": self.language_id,
        }


@dataclass
class Variant:
    """A selectable voice: a display label plus the T3 file that defines it."""

    key: str
    label: str
    t3_file: str
    note: str = ""

    def exists(self, model_dir: Path) -> bool:
        return (model_dir / self.t3_file).is_file()


def default_variants(model_dir: Path) -> list[Variant]:
    """Raw + fine-tuned when both files are there, otherwise whatever exists."""
    candidates = [
        Variant("ft", "Sheng fine-tune", FINETUNED_T3, "the model trained on your data"),
        Variant("base", "Raw Chatterbox", BASE_T3, "the original 23-language model"),
    ]
    available = [v for v in candidates if v.exists(model_dir)]
    return available or candidates


def find_model_dir(hint: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the model dir: explicit path > $SHENG_MODEL_DIR > ./model."""
    if hint:
        return Path(hint).expanduser()
    env = os.environ.get("SHENG_MODEL_DIR")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parent.parent / "model"


class TTSEngine:
    """Lazy, thread-safe, single-model-in-memory TTS runner."""

    def __init__(self, model_dir: str | os.PathLike[str], device: str | None = None):
        self.model_dir = Path(model_dir)
        self.device = device or ("cuda" if _cuda_available() else "cpu")
        self.variants = default_variants(self.model_dir)
        self._model = None
        self._loaded: str | None = None
        self._lock = threading.Lock()
        self._ref_cache: dict[str, str] = {}

    # ------------------------------------------------------------- variants
    def variant(self, key: str) -> Variant:
        for v in self.variants:
            if v.key == key:
                return v
        if not self.variants:
            raise RuntimeError(f"no T3 weights in {self.model_dir}")
        return self.variants[0]

    def labels(self) -> dict[str, str]:
        return {v.key: v.label for v in self.variants}

    @property
    def loaded(self) -> str | None:
        return self._loaded

    def status(self) -> str:
        have = ", ".join(v.key for v in self.variants) or "none"
        loaded = self.loaded or "nothing yet"
        try:
            from sheng_chatterbox.loader import describe_support

            cb = describe_support()
            if not cb.get("importable"):
                wheel = "chatterbox not installed (run `sheng-chatterbox env`)"
            else:
                swap = "yes" if cb.get("t3_model_kwarg") else "no - loader swaps weights"
                wheel = f"chatterbox {cb.get('version')} (t3_model= {swap})"
        except Exception:  # noqa: BLE001 - the UI must render even without the package
            wheel = "chatterbox unknown"
        return (
            f"device={self.device} | model_dir={self.model_dir} | variants={have} | "
            f"in memory={loaded} | {wheel}"
        )

    # ---------------------------------------------------------------- model
    def _unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        self._loaded = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - best effort only
            pass

    def model(self, variant_key: str):
        """Load the variant's T3, swapping out whatever was in memory."""
        variant = self.variant(variant_key)
        if not variant.exists(self.model_dir):
            raise FileNotFoundError(
                f"{variant.t3_file} is missing from {self.model_dir}. "
                "Run `sheng-chatterbox export` (Colab) or download the HF repo first."
            )
        with self._lock:
            if self._loaded == variant.key and self._model is not None:
                return self._model
            self._unload()
            from sheng_chatterbox.loader import load_multilingual

            model = load_multilingual(self.model_dir, self.device, variant.t3_file)
            model.t3.eval()
            self._model = model
            self._loaded = variant.key
            return model

    # ------------------------------------------------------------ inference
    def generate(self, text: str, *, variant: str = "ft", reference_wav: str | None = None, **knobs) -> tuple[int, Any]:
        """Return ``(sample_rate, float32 mono wav)`` for one prompt."""
        text = (text or "").strip()
        if not text:
            raise ValueError("Type something to say first.")
        settings = Settings.from_dict(knobs)
        model = self.model(variant)

        ref = reference_wav or self._default_reference()
        if ref:
            model.prepare_conditionals(str(ref), exaggeration=settings.exaggeration)

        import numpy as np
        import torch

        kwargs: dict[str, Any] = {
            "exaggeration": settings.exaggeration,
            "cfg_weight": settings.cfg_weight,
            "temperature": settings.temperature,
        }
        # multilingual models need the language id; the English model does not
        try:
            with torch.inference_mode():
                wav = model.generate(text, language_id=settings.language_id, **kwargs)
        except TypeError:
            with torch.inference_mode():
                wav = model.generate(text, **kwargs)

        audio = wav.squeeze(0).detach().cpu().to(torch.float32).numpy()
        return int(model.sr), np.ascontiguousarray(audio, dtype="float32")

    def compare(self, text: str, *, reference_wav: str | None = None, **knobs) -> dict[str, tuple[int, Any]]:
        """Render the same prompt with every available variant (raw vs fine-tuned)."""
        out: dict[str, tuple[int, Any]] = {}
        errors: list[str] = []
        for variant in self.variants:
            try:
                out[variant.key] = self.generate(
                    text, variant=variant.key, reference_wav=reference_wav, **knobs
                )
            except Exception as exc:  # noqa: BLE001 - one variant must not kill the A/B
                errors.append(f"{variant.label}: {exc}")
        if not out:
            raise RuntimeError("no variant could render this prompt:\n" + "\n".join(errors))
        return out

    # ------------------------------------------------------------- reference
    def _default_reference(self) -> str | None:
        """A ~6 s clip of the target voice: samples/ in the model dir, else none."""
        if "ref" in self._ref_cache:
            return self._ref_cache["ref"]
        for folder in ("samples", "reference"):
            d = self.model_dir / folder
            if not d.is_dir():
                continue
            for pattern in ("*.wav", "*.flac", "*.mp3"):
                hits = sorted(d.glob(pattern))
                if hits:
                    self._ref_cache["ref"] = str(hits[0])
                    return str(hits[0])
        self._ref_cache["ref"] = ""
        return None

    def reference_path(self) -> str | None:
        return self._default_reference()


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - torch missing = CPU box
        return False
