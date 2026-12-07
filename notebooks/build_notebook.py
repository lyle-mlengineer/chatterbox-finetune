"""Build ../notebooks/sheng_chatterbox_colab.ipynb from source (keeps the notebook reproducible).

    python notebooks/build_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "sheng_chatterbox_colab.ipynb"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip("\n"))


CELLS = [
    md(
        """
# Fine-tune Chatterbox for Sheng (Swahili + English)

A free **T4 Colab** run of the whole pipeline: data → model → **T3 fine-tune** → A/B eval →
export → Hugging Face → a Gradio UI you can talk to at the bottom of this notebook.

**Before you start:** `Runtime → Change runtime type → T4 GPU`.

**What gets trained:** only `T3` (the 0.5B Llama that turns text tokens into speech
tokens). `ve.pt` (voice encoder) and `s3gen.pt` (vocoder) stay frozen, so the audio
quality cannot regress — only *who* and *which accent* changes.

**Time budget on a free T4:** ~6 min setup + ~2 min data + ~3 min model download +
**~1 min pre-flight check** + **~35–55 min for 600 steps** + ~5 min eval. A free Colab session (~3–4 h with a GPU)
fits the whole thing with room to spare. Artifacts live on Google Drive, so a
disconnect costs at most 100 steps.
"""
    ),
    md("## 1. Check the GPU"),
    code(
        """
!nvidia-smi
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no gpu")
name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
print("\\nbf16 supported:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
print("On a T4 the profile is `t4` (fp16, batch 2 x grad-accum 4).")
"""
    ),
    md(
        """
## 2. Get the code

Clone this project (or upload the folder to `/content`). If you forked it, change the URL.
"""
    ),
    code(
        """
REPO = "https://github.com/lyle-mlengineer/chatterbox-finetune.git"
%cd /content
!git clone --depth 1 $REPO chatterbox-finetune 2>/dev/null || echo "already cloned"
%cd /content/chatterbox-finetune
!pip install -q -e .
!sheng-chatterbox --help | head -30
"""
    ),
    md(
        """
## 3. Environment: torch, chatterbox-tts, Google Drive

`sheng-chatterbox env` keeps Colab's CUDA build of torch (a plain
`pip install chatterbox-tts` would replace it and break the GPU) and mounts Drive so
checkpoints survive a disconnect.
"""
    ),
    code(
        """
!sheng-chatterbox env
!sheng-chatterbox doctor
"""
    ),
    md(
        """
Everything lands in `/content/drive/MyDrive/chatterbox-sheng`:

```
pretrained/chatterbox/   base model (ve.pt, s3gen.pt, t3_mtl23ls_v2.safetensors, ...)
data/wav16k/             16 kHz mono clips rebuilt from the HF dataset
manifests/               train.jsonl / val.jsonl
checkpoints/sheng_t3/    step_0000100/... + latest/   (fp16, ~1 GB each)
evals/sheng_t3/          A/B wavs (base vs fine-tuned)
export/                  the loadable model dir you upload
```
"""
    ),
    md(
        """
## 4. Data — `lyle-mlengineer/kenyan-celebs`

42 clips (~21 min) of one speaker, Sheng. Clips are resampled to **16 kHz mono** (what
the voice encoder and the S3 tokenizer read), 4 are held out for validation, and the
transcripts are kept word-for-word — a "cleaned-up" transcript teaches the model wrong
pronunciations.
"""
    ),
    code(
        """
!sheng-chatterbox data
!cat /content/drive/MyDrive/chatterbox-sheng/data/data_report.md
import json
info = json.load(open("/content/drive/MyDrive/chatterbox-sheng/data/dataset_info.json"))
print("clips:", info["train"]["clips"], "train /", info["val"]["clips"], "val")
print("minutes:", info["train"]["duration_min"], "| sample rates:", info["source_sample_rates"])
print("code-switch:", info["code_switch"])
"""
    ),
    md("## 5. Base model"),
    code(
        """
!sheng-chatterbox model
"""
    ),
    md(
        """
## 6. One-batch smoke test (always do this first)

`--dry-run` featurises one batch and runs one forward/backward, printing the tensor
shapes and peak VRAM. If this passes, training will fit.
"""
    ),
    code(
        """
!sheng-chatterbox train --profile t4 --allow-small-gpu --dry-run
"""
    ),
    md(
        """
## 7. Test the model **before** training

`check` loads the real weights and runs them end to end:

| check | what it proves |
|---|---|
| gpu | CUDA is there, bf16 vs fp16 is right for this card |
| chatterbox | the wheel imports, and whether it needs the T3 weight swap |
| weights | `ve.pt` / `s3gen.pt` / tokenizer / base T3 are all present |
| data | manifests parse, and the first clip decodes as 16 kHz audio |
| features | one clip really becomes the five tensors T3 trains on |
| **generate** | the **raw** model speaks one Sheng sentence → `preflight/baseline_raw.wav` |
| **train-step** | 3 real optimizer steps: loss finite, gradients flow, **weights change** |

If `generate` is the "before" audio, `eval --ab` in section 8 is the "after". Listen to
both once you are done — that is the entire claim of this project.

Takes about a minute on a T4. `train` also runs it automatically (`--skip-check` to bypass).
"""
    ),
    code(
        """
!sheng-chatterbox check
"""
    ),
    code(
        """
# play the raw baseline now, so the comparison later is honest
import glob
from IPython.display import Audio, display
from pathlib import Path

base = Path("/content/drive/MyDrive/chatterbox-sheng/preflight/baseline_raw.wav")
print("baseline exists:", base.exists())
if base.exists():
    display(Audio(str(base)))
print("")
print(open("/content/drive/MyDrive/chatterbox-sheng/preflight/report.md").read())
"""
    ),
    md(
        """
## 8. Train

~600 optimizer steps at an effective batch of 8. `--max-hours` stops cleanly before
Colab kills the session; re-running the cell resumes from `latest/`.

**What you should see while it runs:**

* a featurisation pass first (`[train] featurising clips: 100%|…| 38/38`) — the first epoch
  would otherwise look frozen;
* the driver's own progress line every 10 s, which survives having the trainer's output
  redirected to a log file:
  `[train] ████████░░░░░░░░░░░░░░░░ 214/600  36% · loss 1.9421 · 4.21 s/step · eta 27m 05s`
* the trainer's step bar with loss and ETA (`--progress on|off|auto`).

> Re-running this cell after a disconnect is **the** workflow: it resumes, it does not restart.
"""
    ),
    code(
        """
!sheng-chatterbox train --profile t4 --allow-small-gpu --steps 600 --max-hours 2.5
"""
    ),
    code(
        """
!sheng-chatterbox status
"""
    ),
    md(
        """
## 9. Compare raw vs fine-tuned

`eval --ab` renders the same five prompts with **both** models, using the same
reference clip and the same knobs, and writes `eval.json` / `eval.md`.

How to judge: listen once with the transcript in front of you, then once without.
Good = new Sheng text is intelligible **and** it sounds like the speaker. If it is
only right on training sentences, you are overfitting — take an earlier checkpoint
(`--step 400`).
"""
    ),
    code(
        """
!sheng-chatterbox eval --ab --step latest
"""
    ),
    code(
        """
import glob, json
from IPython.display import Audio, display
from pathlib import Path

root = Path("/content/drive/MyDrive/chatterbox-sheng/evals/sheng_t3")
latest = max(root.glob("*"), key=lambda p: p.stat().st_mtime)
results = json.loads((latest / "eval.json").read_text())

for prompt in results["prompts"].get("base", {}):
    print(f"\\n=== {prompt} ===")
    for variant in results["variants"]:
        info = results["prompts"][variant].get(prompt, {})
        label = "RAW model " if variant == "base" else "FINE-TUNE "
        if "file" in info:
            print(label, f"{info['audio_seconds']}s  RTF {info['rtf']}")
            display(Audio(info["file"]))
        else:
            print(label, "failed:", info.get("error"))
"""
    ),
    md("## 10. Export the loadable model directory"),
    code(
        """
!sheng-chatterbox export --step latest
!ls -lh /content/drive/MyDrive/chatterbox-sheng/export/latest
"""
    ),
    md(
        """
## 11. Hugging Face hosting

Creates `lyle-mlengineer/chatterbox-sheng`, uploads the exported directory **plus** the
raw T3 so the hosted copy can do its own A/B, and writes a model card.

Needs a **write** token from <https://huggingface.co/settings/tokens>.
"""
    ),
    code(
        """
from huggingface_hub import login
login()  # paste a WRITE token
"""
    ),
    code(
        """
from pathlib import Path
from huggingface_hub import HfApi, upload_folder

REPO_ID = "lyle-mlengineer/chatterbox-sheng"      # <-- change to your user/org
EXPORT = Path("/content/drive/MyDrive/chatterbox-sheng/export/latest")
ART = Path("/content/drive/MyDrive/chatterbox-sheng")

api = HfApi()
api.create_repo(REPO_ID, repo_type="model", exist_ok=True)

# the exported dir already has s3gen.pt / ve.pt / tokenizer / fine-tuned t3_cfg
api.upload_folder(folder_path=str(EXPORT), repo_id=REPO_ID, repo_type="model",
                  commit_message="Chatterbox T3 fine-tune for Sheng")

# ...and the raw T3 too, so the Space / API can A/B against the untouched model
raw = ART / "pretrained" / "chatterbox" / "t3_mtl23ls_v2.safetensors"
if raw.exists():
    api.upload_file(path_or_fileobj=str(raw), path_in_repo=raw.name,
                    repo_id=REPO_ID, repo_type="model",
                    commit_message="base T3 (for raw vs fine-tuned comparison)")

print(f"https://huggingface.co/{REPO_ID}")
"""
    ),
    code(
        """
CARD = '''---
language: [sw, en]
license: mit
base_model: ResembleAI/chatterbox
tags: [text-to-speech, chatterbox, swahili, sheng, code-switching]
---

# Chatterbox x Sheng (Swahili + English)

A T3-only fine-tune of `ResembleAI/chatterbox` (multilingual) on 21 minutes of Sheng
speech (`lyle-mlengineer/kenyan-celebs`, speaker "abel"). `ve.pt` and `s3gen.pt` are
unchanged, so audio quality matches the base model; what changed is the accent,
timbre and the Swahili/English mixing.

## Use

```python
from chatterbox.mtl_tts import ChatterboxMultilingualTTS as TTS

# newer chatterbox-tts builds accept t3_model=:
model = TTS.from_local("chatterbox-sheng", "cuda", t3_model="t3_cfg.safetensors")

# 0.1.7 from PyPI does not - load the base model, then copy the fine-tuned T3 in:
model = TTS.from_local("chatterbox-sheng", "cuda")
from safetensors.torch import load_file
model.t3.load_state_dict(load_file("chatterbox-sheng/t3_cfg.safetensors"), strict=True)

model.prepare_conditionals("six-seconds-of-the-voice.wav", exaggeration=0.5)
wav = model.generate("Sasa wewe, unajua vile mambo iko.", language_id="sw",
                     exaggeration=0.5, cfg_weight=0.5, temperature=0.8)
```

`t3_mtl23ls_v2.safetensors` in this repo is the **raw** model, included so you can
compare. Keep `exaggeration=0.5`, the value used in training.

## Honest limits

21 minutes is small. The model copies the speaker and the code-switch rhythm well and
drifts on long or unusual text. Dataset and recipe: `chatterbox-finetune`.
'''
Path("/tmp/README.md").write_text(CARD)
api.upload_file(path_or_fileobj="/tmp/README.md", path_in_repo="README.md",
                repo_id=REPO_ID, repo_type="model", commit_message="model card")
print("card uploaded")
"""
    ),
    md(
        """
## 12. Test UI right here (Gradio)

Same UI as the hosted Space and the Modal app: a **Speak** tab and a **Compare**
tab that renders one sentence with the raw model and the fine-tune side by side.

`share=True` gives you a temporary public link (looks like `https://xxxx.gradio.live`).
"""
    ),
    code(
        """
!pip install -q "gradio>=4.44,<6"
import os
os.environ["SHENG_MODEL_DIR"] = "/content/drive/MyDrive/chatterbox-sheng/export/latest"
!python -m app.ui --model-dir "$SHENG_MODEL_DIR" --share
"""
    ),
    md(
        """
The launch cell blocks the notebook while the server runs — that is correct: open the
link, press **Stop**, carry on.

### Same UI without a browser tab (audio in the notebook)

```python
from app.engine import TTSEngine
engine = TTSEngine("/content/drive/MyDrive/chatterbox-sheng/export/latest")
for key, (sr, audio) in engine.compare("Sasa wewe, unajua vile mambo iko.").items():
    display(Audio(audio, rate=sr))
```
"""
    ),
    md(
        """
## 13. Deploy on Modal (persistent, scale-to-zero)

Run this **from your laptop**, not Colab (Modal needs a browser login):

```bash
git clone https://github.com/lyle-mlengineer/chatterbox-finetune && cd chatterbox-finetune
pip install modal
modal setup
modal run deploy/modal_app.py::prepare      # pulls base + your HF T3 into a Volume
modal deploy deploy/modal_app.py             # prints the public URL
```

You get `/ui` (Gradio), `/health`, `/voices`, `/generate`, `/compare`. A T4 with
`min_containers=0` and a 5-minute warm window is a few cents per demo session.
"""
    ),
    code(
        """
# Optional: drive the deployed Modal endpoint from here with requests
# import requests
# URL = "https://<workspace>--sheng-tts-web.modal.run"
# r = requests.post(f"{URL}/compare", json={"text": "Sasa wewe, mambo iko?"}, timeout=300)
# clips = r.json()["clips"]
# for key, clip in clips.items():
#     import base64, io
#     display(Audio(io.BytesIO(base64.b64decode(clip["wav_base64"]))))
print("see the cell above")
"""
    ),
    md(
        """
## 14. If something breaks

| symptom | cause | fix |
|---|---|---|
| `CUDA out of memory` | batch too large for 16 GB | `--profile t4 --allow-small-gpu` (2×4), close the UI before training |
| `profile 't4' needs --allow-small-gpu` | guard rail, not an error | add the flag |
| loss flat at ~7 | LR too high or data unusable | `--learning-rate 2e-5`, check `data_report.md` |
| sounds like the speaker but ignores new text | overfitting | stop earlier (`--steps 400`), or use `--step 400` for eval |
| audio is noise | wrong `language_id` or empty reference clip | `language_id="sw"`, a clean 6–10 s reference |
| `TypeError: from_local() got an unexpected keyword argument 't3_model'` | the installed `chatterbox-tts` predates the `t3_model=` argument (0.1.7 from PyPI) | already handled — the repo loads through `sheng_chatterbox.loader.load_multilingual()`, which falls back to loading the base model and swapping the T3 weights. Pull the latest repo and re-run |
| looks frozen at step 0 | featurising the dataset (a minute or two) or downloading weights | the `featurising clips` bar is the tell; `sheng-chatterbox check` does this before training |
| `check` fails on `train-step` | NaN loss, or weights not changing after a step | read `preflight/report.md`; try `--learning-rate 2e-5` |
| `torch` broken after install | `pip install chatterbox-tts` replaced CUDA torch | `Runtime → Restart session`, then `sheng-chatterbox env` |
| disk full on Drive | checkpoints kept | `--keep-last 2`, delete old `step_*` dirs |
"""
    ),
]


def main() -> None:
    nb = nbf.v4.new_notebook(cells=CELLS)
    nb.metadata.update(
        {
            "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
        }
    )
    nbf.validate(nb)
    nbf.write(nb, str(OUT))
    print(f"wrote {OUT} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
