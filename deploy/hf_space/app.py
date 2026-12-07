"""Hugging Face Space entry point (Gradio SDK).

Deploy from this folder:

    hf auth login
    hf repo create sheng-tts --repo-type space --space-sdk gradio
    hf upload sheng-tts ./deploy/hf_space . --repo-type space   # or: git push

The Space downloads the exported model directory from the Hub on first start and
serves the same UI as Colab and Modal. Set ``SHENG_HF_REPO`` in the Space
variables if your repo is not the default.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MODEL_REPO = os.environ.get("SHENG_HF_REPO", "lyle-mlengineer/chatterbox-sheng")
MODEL_DIR = Path(os.environ.get("SHENG_MODEL_DIR", "/tmp/sheng-model"))
DEVICE = os.environ.get("SHENG_DEVICE", "cuda")

# The Space only ships this file, so put the repo's `app/` package on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent))


def fetch_model() -> Path:
    """Pull the exported dir (base files + t3_cfg.safetensors) from the Hub once."""
    from huggingface_hub import snapshot_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if (MODEL_DIR / "s3gen.pt").exists() and any(MODEL_DIR.glob("t3*.safetensors")):
        return MODEL_DIR
    snapshot_download(
        MODEL_REPO,
        local_dir=str(MODEL_DIR),
        allow_patterns=["*.pt", "*.safetensors", "*.json", "*.txt", "*.wav", "README.md"],
        token=os.environ.get("HF_TOKEN") or None,
    )
    return MODEL_DIR


def build():
    from app.engine import TTSEngine
    from app.ui import build_demo

    engine = TTSEngine(fetch_model(), DEVICE)
    return build_demo(engine, title="Sheng TTS - Chatterbox fine-tune", share_note="(Hugging Face Space)")


demo = build()

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
