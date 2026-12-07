"""Deploy the Sheng Chatterbox fine-tune on Modal (T4 by default).

Three commands, in order:

    pip install modal
    modal setup                       # once per machine: links your account
    modal run deploy/modal_app.py::prepare     # download base + fine-tuned weights into the Volume
    modal serve deploy/modal_app.py            # hot-reload dev URL (Ctrl-C stops it)
    modal deploy deploy/modal_app.py           # permanent URL

What you get:

    https://<workspace>--sheng-tts-web.modal.run/ui        the Gradio UI
    https://<workspace>--sheng-tts-web.modal.run/health    JSON status
    https://<workspace>--sheng-tts-web.modal.run/generate  POST {text, variant} -> wav
    https://<workspace>--sheng-tts-web.modal.run/compare   POST -> both voices, base64

Weights live in a Modal Volume (``sheng-tts-weights``), so a cold start is a
disk read, not a 3 GB Hugging Face download.

Environment (set inside the app, or override with ``--env``):

    SHENG_HF_REPO   HF model repo holding your exported ``t3_cfg.safetensors``
    SHENG_HF_FILE   file name inside that repo (default ``t3_cfg.safetensors``)
    SHENG_DEVICE    ``cuda`` (default) or ``cpu``
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = "sheng-tts"
VOLUME_NAME = "sheng-tts-weights"
MODEL_DIR = "/models/sheng"           # base files + both T3 files, one directory
BASE_REPO = "ResembleAI/chatterbox"   # source of ve.pt / s3gen.pt / the raw T3
BASE_T3 = "t3_mtl23ls_v2.safetensors"
FT_T3 = "t3_cfg.safetensors"

# Where the fine-tuned weights live. Point this at your own repo after training.
HF_REPO = os.environ.get("SHENG_HF_REPO", "lyle-mlengineer/chatterbox-sheng")
HF_FILE = os.environ.get("SHENG_HF_FILE", FT_T3)

app = modal.App(APP_NAME)

ROOT = Path(__file__).resolve().parent.parent  # repo root (this file lives in deploy/)

weights = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Chatterbox needs ffmpeg + libsndfile for mp3/flac handling and soundfile IO.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .pip_install(
        "torch==2.7.1",
        "torchaudio==2.7.1",
        index_url="https://download.pytorch.org/whl/cu126",
    )
    .pip_install(
        "chatterbox-tts==0.1.7",
        "gradio>=4.44,<6",
        "fastapi[standard]>=0.115",
        "huggingface_hub[hf_transfer]>=0.25",
        "soundfile>=0.12",
        "librosa>=0.10",
        "numpy<2.3",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/models/hf"})
    .add_local_dir(str(ROOT / "app"), remote_path="/root/app", copy=True)
    .add_local_dir(str(ROOT / "src"), remote_path="/root/src", copy=True)
    .add_local_file(str(ROOT / "pyproject.toml"), remote_path="/root/pyproject.toml", copy=True)
    .run_commands("cd /root && pip install -e .")
)


# --------------------------------------------------------------------- weights
@app.function(
    image=image,
    volumes={"/models": weights},
    timeout=60 * 30,
    secrets=[modal.Secret.from_name("huggingface", required=False)],
)
def prepare(force: bool = False) -> str:
    """Copy the base model + your fine-tuned T3 into the Volume, once."""
    from huggingface_hub import hf_hub_download, snapshot_download

    target = Path(MODEL_DIR)
    target.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    have_base = (target / BASE_T3).exists() and (target / "s3gen.pt").exists()
    if force or not have_base:
        print(f"downloading {BASE_REPO} -> {target}")
        snapshot_download(
            BASE_REPO,
            local_dir=str(target),
            allow_patterns=["*.pt", "*.safetensors", "*.json", "*.txt", "*.yaml"],
            token=token,
        )
    else:
        print("base model already in the volume")

    if force or not (target / FT_T3).exists():
        print(f"downloading {HF_REPO}/{HF_FILE} -> {target / FT_T3}")
        got = hf_hub_download(HF_REPO, HF_FILE, token=token)
        (target / FT_T3).write_bytes(Path(got).read_bytes())
        # keep a copy of the model card so /health can say where it came from
        try:
            card = hf_hub_download(HF_REPO, "README.md", token=token)
            (target / "FINETUNE_CARD.md").write_bytes(Path(card).read_bytes())
        except Exception:  # noqa: BLE001 - a missing card is not an error
            pass
    else:
        print("fine-tuned T3 already in the volume")

    for path in sorted(target.iterdir()):
        print(f"  {path.name:42s} {path.stat().st_size / 1e6:8.1f} MB")
    weights.commit()
    return str(target)


# ------------------------------------------------------------------- inference
@app.cls(
    image=image,
    gpu="T4",                     # the same card the recipe was tuned on
    volumes={"/models": weights},
    scaledown_window=5 * 60,      # keep the container warm for 5 min after use
    timeout=10 * 60,
    min_containers=0,             # scale to zero: no idle GPU bill
)
@modal.concurrent(max_inputs=8)   # one model, several listeners
class ShengTTS:
    @modal.enter()
    def load(self) -> None:
        import sys

        sys.path.insert(0, "/root")
        from app.engine import TTSEngine

        self.engine = TTSEngine(MODEL_DIR, os.environ.get("SHENG_DEVICE", "cuda"))
        print(self.engine.status())
        # Warm the fine-tuned model so the first visitor does not pay the load cost.
        self.engine.model("ft")

    @modal.method()
    def say(self, text: str, variant: str = "ft") -> bytes:
        from app.api import _wav_bytes

        sr, audio = self.engine.generate(text, variant=variant)
        return _wav_bytes(audio, sr)

    @modal.asgi_app()
    def web(self):
        import sys

        sys.path.insert(0, "/root")
        from app.api import create_app

        return create_app(MODEL_DIR, mount_ui=True)


# ------------------------------------------------------------------ smoke test
@app.local_entrypoint()
def selftest(text: str = "Sasa wewe, unajua vile mambo iko. Let me tell you, hii ni serious.") -> None:
    """`modal run deploy/modal_app.py` - download weights if needed, render one clip."""
    prepare.remote()
    wav = ShengTTS().say.remote(text, "ft")
    out = Path("sheng_selftest.wav")
    out.write_bytes(wav)
    print(f"wrote {out} ({len(wav) / 1024:.0f} KiB) - play it to confirm the deployment")
