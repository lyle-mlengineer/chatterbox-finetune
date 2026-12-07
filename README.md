# Chatterbox → Sheng (Swahili + English)

**Teach an open-source TTS model to talk like Nairobi — on one free Colab T4.**

This repo is the whole path, written for people who have never fine-tuned anything:
the concepts, the dataset, the training script, the evaluation that proves it worked,
Hugging Face hosting, a Modal deployment, and two UIs (Colab + web) that put the
**raw model next to the fine-tune** so anyone can hear the difference.

```
 raw Chatterbox  "Sasa wewe, unajua vile mambo iko..."   →  Swahili with a foreign accent
 fine-tuned      "Sasa wewe, unajua vile mambo iko..."   →  Sheng, the speaker you trained on
```

> ### The 60-second version
> Chatterbox is three parts: a **voice encoder** (who is talking), a **T3 language
> model** (text → speech tokens) and **s3gen** (speech tokens → audio). We freeze the
> first and last and train **only T3** — 0.5 B parameters — on 21 minutes of Sheng
> speech. Audio quality can't get worse, because the vocoder never changes. Cost: one
> free Colab session.

---

## Contents

| | |
|---|---|
| [1. What you get](#1-what-you-get) | files, outputs, demo links |
| [2. Quickstart (Colab, ~1 hour)](#2-quickstart-colab-1-hour) | 10 commands, end to end |
| [3. The concepts, from zero](#3-the-concepts-from-zero) | AI/ML, TTS, transformers, tokenization, embeddings, attention, sampling, fine-tuning |
| [4. The recipe](#4-the-recipe) | data → frozen parts → hyperparameters → checkpoints |
| [5. Raw vs fine-tuned: how to test](#5-raw-vs-fine-tuned-how-to-test) | A/B, metrics, what "good" sounds like |
| [6. Hugging Face hosting](#6-hugging-face-hosting) | model repo + Gradio Space |
| [7. Deploy on Modal](#7-deploy-on-modal) | scale-to-zero GPU + UI + HTTP API |
| [8. The three test UIs](#8-the-three-test-uis) | Colab, Space, Modal, local |
| [9. Other Kenyan languages](#9-other-kenyan-languages) | Kikuyu, Luo, Kamba, Kalenjin, Luhya… |
| [10. Troubleshooting](#10-troubleshooting) | the errors you will actually hit |
| [11. Cost, time, limits, ethics](#11-cost-time-limits-ethics) | honest numbers |

---

## 1. What you get

```
chatterbox-finetune/
├── README.md                  ← you are here
├── notebooks/
│   ├── sheng_chatterbox_colab.ipynb   ← the whole run, incl. a Gradio UI at the end
│   └── build_notebook.py              ← regenerates the notebook
├── src/sheng_chatterbox/      ← the pipeline (CLI + trainer)
│   ├── dataset.py             HF dataset → 16 kHz WAVs → train/val manifests
│   ├── t3data.py              featurisation: text tokens, speech tokens, speaker emb
│   ├── train_t3.py            the fine-tune loop (resume, checkpoints, AMP)
│   ├── loader.py              version-tolerant model loading (see §6.1 / troubleshooting)
│   ├── preflight.py           `check`: generate + real optimizer steps before training
│   ├── progressbar.py         progress bars in one place (SHENG_NO_PROGRESS=1 to silence)
│   ├── infer.py               A/B eval + export of a loadable model dir
│   ├── config.py              GPU profiles (t4 / l4 / a100 / cpu)
│   ├── progress.py / cli.py   `sheng-chatterbox` command line
│   └── env.py                 pinned install that keeps Colab's CUDA torch
├── app/                       ← the UI + API used everywhere
│   ├── engine.py              loads raw vs fine-tuned, generates, compares
│   ├── ui.py                  Gradio Blocks (Speak / Compare / How it was made)
│   └── api.py                 FastAPI: /health /voices /prompts /generate /compare + /ui
├── deploy/
│   ├── modal_app.py           Modal app (T4, Volume-cached weights, UI + API)
│   └── hf_space/              Hugging Face Space (Gradio SDK) files
├── configs/                   reference YAML for the T4/L4/A100 runs
├── docs/progress-log.md       the runs that produced this recipe
└── slides/                    the presentation (PPTX / PDF / DOCX handbook)
```

**What the pipeline produces** (in `artifacts/`, i.e. Google Drive on Colab):

| output | what it is |
|---|---|
| `checkpoints/sheng_t3/step_0000400/t3_cfg.safetensors` | a 1 GB fp16 T3 checkpoint |
| `evals/sheng_t3/latest/{base,step_0000400}__*.wav` | the same 5 prompts from both models |
| `export/latest/` | a directory `from_local()` loads directly — **this is your model** |
| `data/data_report.md` | minutes, sample rates, drops, code-switch stats |

---

## 2. Quickstart (Colab, ~1 hour)

Open `notebooks/sheng_chatterbox_colab.ipynb` in Colab, set
`Runtime → Change runtime type → T4 GPU`, and run the cells. If you prefer the
terminal, this is exactly what the notebook runs:

```bash
# 0. Colab VM, GPU on
git clone https://github.com/lyle-mlengineer/chatterbox-finetune.git
cd chatterbox-finetune && pip install -q -e .

# 1. torch + chatterbox-tts + Drive (keeps Colab's CUDA build of torch)
sheng-chatterbox env

# 2. dataset -> 16 kHz wavs -> manifests  (42 clips, ~21 min, 4 held out)
sheng-chatterbox data

# 3. base model snapshot (ve.pt, s3gen.pt, t3_mtl23ls_v2.safetensors, tokenizer)
sheng-chatterbox model

# 4. TEST THE MODEL FIRST - loads it, generates one sentence, runs real optimizer steps
sheng-chatterbox check

# 5. train (it re-runs the check first unless --skip-check; --max-hours stops before Colab does)
sheng-chatterbox train --profile t4 --allow-small-gpu --steps 600 --max-hours 2.5

# 6. raw vs fine-tuned, same prompts, same reference clip
sheng-chatterbox eval --ab

# 7. package a loadable model dir (+ zip + samples)
sheng-chatterbox export

# 8. talk to it
python -m app.ui --model-dir /content/drive/MyDrive/chatterbox-sheng/export/latest --share
```

`--profile t4 --allow-small-gpu` is the 16 GB path: fp16, batch 2 × grad-accum 4
(effective batch 8, identical to L4/A100 — the same `--steps` means the same thing).

`check` writes `artifacts/preflight/report.md` and, most usefully,
`artifacts/preflight/baseline_raw.wav` — the **raw model saying one Sheng sentence before
any training**. That file is the "before" half of every comparison you make later.

**Got disconnected?** Re-run `sheng-chatterbox env` (cheap, it skips if installed) and
then `sheng-chatterbox train ...` — it resumes from `latest/`, losing at most
`--save-interval` (100) steps.

---

## 3. The concepts, from zero

Read this once and the recipe stops looking like magic. (The deck in `slides/` covers
the same ground with diagrams.)

### 3.1 Machine learning in one paragraph

A model is a big pile of numbers (parameters) plus a fixed recipe (the architecture).
You show it examples, it guesses, you measure how wrong the guess was (**loss**), and
an optimiser nudges every number slightly in the direction that lowers the loss
(**gradient descent**). Repeat a few million times. That is all training is.

Two vocabularies you'll see everywhere:

* **Pre-training** — learn general structure from a huge pile of unlabelled data
  (all of Swahili text, or 0.5 M hours of speech). Expensive, done once, by someone else.
* **Fine-tuning** — start from those weights and keep training on *your* small,
  specific data. Cheap, done by you, and that is this repo.

### 3.2 How a text-to-speech model works

Modern TTS is two models in a trench coat:

```
text ──tokenizer──► tokens ──[T3 language model]──► speech tokens ──[s3gen]──► audio
                                                                     ▲
        reference wav ──[voice encoder]──► speaker embedding ────────┘
```

1. **Text tokenizer** turns characters/sub-words into integer IDs. Chatterbox's
   multilingual model uses a grapheme tokenizer over 23 languages (Swahili included),
   so `habari` becomes a short list of IDs — no pronunciation dictionary.
2. **T3** (a 0.5 B Llama) predicts speech tokens: chunked units of audio that come from
   a neural audio codec (S3). Think of them as "letters, but for sound". Speech runs at
   **25 tokens/second**, so 10 seconds of audio is ~250 predictions.
3. **s3gen** is the vocoder — it turns those tokens back into a 24 kHz waveform.
4. **The voice encoder** turns ~6 seconds of a reference clip into a 256-number vector.
   That vector is *how the model knows who to sound like* — it is voice cloning, and it
   is also why you can fine-tune a language without recording a studio actor.

So "speak Sheng" means: T3 must learn to map Swahili/English text to speech tokens the
way your speaker produces them.

### 3.3 Transformers, in four ideas

An LLM (and T3) is a **transformer**: a stack of identical blocks that shuffle
information between positions in the sequence.

* **Tokenization** — text → integers. `"sasa wewe"` → `[42, 71, …]`. Sub-word
  tokenizers (BPE, unigram, sentencepiece) keep common words whole and split rare ones.
* **Embeddings** — each integer becomes a vector (e.g. 2048 numbers). Embeddings are
  learned: words used similarly end up pointing in similar directions. Position
  information (rotary, RoPE, in Chatterbox) is mixed in so the model knows order.
* **Attention** — every position asks "which other positions matter to me?" and mixes
  their vectors in. *Self-attention* = look at the same sequence; *cross-attention* =
  look at something else (the text, or the reference voice). Causal masking stops a
  position from seeing the future — that is what makes generation possible left to right.
* **Feed-forward + norm** — a per-position MLP and residual connections that let deep
  stacks actually train. Repeat this block ~30 times and you have a language model.

**Sampling** is how you pick the next token from the model's probability distribution:

| knob | what it does | TTS intuition |
|---|---|---|
| `temperature` | divides the logits; ↓ = greedy and repeatable, ↑ = varied and risky | 0.8 is a good default; >1.0 starts babbling |
| top-k / top-p | throw away the improbable tail before sampling | stops rare-token pops |
| repetition penalty | discourage tokens already used | stops loops in long text |
| CFG (classifier-free guidance) | blend "conditioned" and "unconditioned" predictions | Chatterbox's `cfg_weight`: how hard to follow the text vs. the voice |

Chatterbox also exposes **exaggeration** (`emotion_adv`): a single number, 0.5 =
neutral, that is injected as a conditioning vector. It changes delivery, not words.

### 3.4 The variants of TTS, and where Chatterbox sits

| family | how it works | examples | good at | weak at |
|---|---|---|---|---|
| **Concatenative** | glue recorded syllables/words | old phone menus | perfectly clear, tiny | robotic, needs hours of studio audio |
| **Statistical parametric** (HMM/DNN) | predict acoustic features, vocoder builds audio | older MaryTTS voices | small, fast | buzzy, flat |
| **Sequence-to-sequence spectrogram** (Tacotron/FastSpeech) | text → mel spectrogram → vocoder | early neural TTS | natural | one voice per model, unstable on odd text |
| **Flow-matching / diffusion** | iteratively denoise to audio | F5-TTS, E2-TTS, Dia, VoxCPM | very natural, zero-shot cloning | slower inference, needs a GPU |
| **Autoregressive token / LLM-based** | language model over audio codec tokens | **Chatterbox**, Tortoise, XTTS-style | expressive, clone from seconds, code-switching | can drift/hallucinate on long text |
| **Codec/streaming (real-time)** | token LM or flow, chunked for latency | Chatterbox-Turbo, Sauti streaming | sub-200 ms agents | less expressive |

**Chatterbox** = autoregressive T3 (Llama backbone) **+** flow-matching s3gen vocoder, MIT
licensed code and weights, 23 languages, watermarked output. That combination — an LLM
you can fine-tune like a text model, with a frozen high-quality vocoder — is exactly why
this recipe is short.

### 3.5 Why we fine-tune T3 only

| component | role | trained here? | why |
|---|---|---|---|
| `ve.pt` voice encoder | reference clip → speaker vector | ❌ frozen | it is voice cloning; you don't need to learn a new person, you supply a clip |
| **T3** | text tokens → speech tokens | ✅ **full fine-tune** | this is where accent, rhythm and language live |
| `s3gen.pt` | speech tokens → 24 kHz audio | ❌ frozen | keeps audio fidelity identical to the base model |
| text tokenizer | graphemes → IDs | ❌ frozen | Swahili `sw` already exists; Sheng is Latin-script code-switching |

Consequences you can rely on: the fine-tune **cannot** make audio quality worse, cannot
invent a new voice on its own (the reference clip rules), and is ~1 GB to ship.

---

## 4. The recipe

### 4.1 Data first

| property | value | why it matters |
|---|---|---|
| source | `lyle-mlengineer/kenyan-celebs` (HF datasets) | columns `audio`, `speaker`, `text` |
| clips | 42 × ~30 s ≈ **21 minutes**, one speaker (`abel`) | one voice, one accent, no speaker confusion |
| audio in | resampled to **16 kHz mono PCM16** | exactly what `ve` and the S3 tokenizer read |
| audio out | 24 kHz | s3gen is untouched |
| split | 38 train / 4 held out (`--val-clips 4`) | held-out clips are *unseen speech*, the honest test |
| transcript | kept word-for-word | a "tidied" transcript teaches wrong pronunciations |

Notes that cost us real debugging time:

* Transcripts must match the audio **word for word**, including the English words
  inside Swahili sentences. Code-switch spelling (`si serious` / `ni serious`) is
  learned by the model — do not "fix" it.
* Do not chop clips into smaller pieces unless you have forced alignment; a mismatched
  transcript hurts voice cloning far more than a 30 s clip costs in VRAM.
* 21 minutes is *small*. That is the point of this recipe: it proves you can get an
  audible, useful Sheng voice from a hobby-sized dataset. More data = better, always.

### 4.2 Featurisation (what one training example is)

For each clip, `t3data.py` builds exactly what `generate()` consumes at inference:

| tensor | shape / type | meaning |
|---|---|---|
| `text_tokens` | int64, `[START] …text… [STOP]` | grapheme IDs, language `sw` |
| `speech_tokens` | int64, `[START] …S3 ids… [STOP]` | the answer T3 must predict |
| `t3_cond_speaker_emb` | float32 `[256]` | who is talking |
| `t3_cond_prompt_speech_tokens` | int64 `[150]` | the "how" — first 6 s of the clip |
| `t3_cond_emotion_adv` | float32 scalar | exaggeration, `0.5` |

This is cached as `.npz` keyed by *file + transcript + featuriser settings*, so a
re-run is seconds, not minutes, and editing a transcript invalidates only that clip.

### 4.3 Hyperparameters (T4)

| knob | T4 value | notes |
|---|---|---|
| trainable params | ~0.5 B (T3 only) | `ve` + `s3gen` frozen, `requires_grad=False` |
| precision | **fp16** + grad scaler | Turing has no native bf16 — bf16 silently becomes slow fp32 |
| batch | 2 × grad-accum 4 = **8 effective** | same effective batch on T4 / L4 / A100 |
| optimiser | AdamW (0.9, 0.95), wd 0.01 | β2 0.95 is the LLM norm |
| LR | 5e-5, 50-step linear warmup then cosine → 0 | full fine-tune LR, not LoRA LR |
| grad clip | 1.0 | keeps the occasional clip-length spike from wrecking a step |
| steps | 600 | ~35–55 min on a free T4 |
| text cap | 512 tokens | prompts longer than the clips teach drift |
| speech cap | 1024 tokens ≈ 40 s | 25 tokens/s |
| save / keep | every 100 steps, keep last 3 | disconnect costs ≤ 100 steps; ~1 GB per checkpoint |
| seed | 1337 | reproducible splits |

**Why steps and not epochs:** 38 clips at effective batch 8 is 5 updates per epoch.
Epochs are meaningless at this size; you tune by *listening to checkpoints*.

### 4.4 The loop, honestly

```python
for step in range(start, total_steps):
    batch = next(endless(loader))                  # 2 clips
    with autocast(cuda, fp16):
        loss_text, loss_speech = t3.loss(...)      # two heads, one sum
        loss = loss_text + loss_speech
    scaler.scale(loss / grad_accum).backward()     # 4 micro-batches per update
    scaler.unscale_(opt); clip_grad_norm_(1.0)
    scaler.step(opt); scaler.update()              # lr from the cosine schedule
    if step % 100 == 0: save_fp16_checkpoint()     # + refresh latest/
```

Everything about a run is in the checkpoint directory: `t3_cfg.safetensors` (fp16
weights), `training_state.json` (step, losses, argv), `run_config.json` (resolved
args). Resuming restores the weights **and** the step counter, so the LR schedule
continues instead of restarting.

### 4.5 The failure mode: overfitting

21 minutes of audio and 0.5 B parameters — the model can memorise the dataset. Symptoms:

* it sounds great on sentences from the dataset and **ignores new text**
* it repeats phrases, or the audio loops
* loss on the held-out clips drops then rises while train loss keeps falling

Fixes, in order: take an **earlier checkpoint** (`eval --step 400`), fewer steps, lower
LR (`2e-5`), more data. Always keep the checkpoint that still follows *new* text — that
is the one that generalises, and it is rarely the last one.

### 4.6 The Msingi-style playbook

[MsingiAI](https://www.msingiai.com) (Nairobi) builds Swahili-first speech models —
`sauti` ASR/TTS, and open releases such as `msingiai/sauti-tts-sm` and a Swahili
fine-tune of Dia-1.6B. This repo follows the same three principles, with an
MIT-licensed backbone anyone can retrain:

1. **Swahili is the matrix, English is embedded.** Not translation — code-switching is
   how people actually speak. Sheng is the hardest, most useful version of that test.
2. **Train small, evaluate brutally.** 21 minutes and 600 steps, judged by listening to
   held-out prompts against the raw model, not by a loss curve.
3. **Own the whole path.** Data → fine-tune → A/B → Hub → Modal, all reproducible, all
   replaceable. If you'd rather have the full 126-hour data scale, that's a bigger
   compute budget and the *same* recipe.

Where the two differ: Msingi's released models are trained from scratch or full-SFT on
hundreds of hours; this recipe is deliberately the 1-hour, single-GPU version, so a
student can reproduce it today. If you want to point the pipeline at a different
backbone, only `t3data.py` (featurisation) and the `load_model()` call in
`train_t3.py` are architecture-specific — everything else is data, loop and evaluation.

---

## 5. Raw vs fine-tuned: how to test

### 5.1 The A/B eval that ships with the repo

```bash
sheng-chatterbox eval --ab --step latest
```

* loads the **base** `t3_mtl23ls_v2.safetensors` and the checkpoint,
* renders five fixed prompts with *the same reference clip and knobs*
  (`exaggeration 0.5`, `cfg_weight 0.5`, `temperature 0.8`),
* writes `evals/sheng_t3/<step>/eval.json`, `eval.md`, and
  `base__<prompt>.wav` / `step_0000400__<prompt>.wav`,
* logs **audio seconds** and **RTF** (real-time factor = wall time ÷ audio time) per render.

The prompt set is designed to separate memorisation from generalisation:

| prompt key | what it probes |
|---|---|
| `sheng_casual` | the target register: Swahili grammar + English words |
| `sheng_swahili` | did pure Swahili quality survive the fine-tune? |
| `sheng_english` | does it still handle English-only stretches? |
| `unseen_vocab` | words that appear **nowhere** in the dataset (`passport`, `documents`) |
| `long_form` | five sentences — where autoregressive drift shows up first |

### 5.2 Listen like a reviewer

1. Read the transcript, then play. **Intelligibility** first: could a Nairobi listener
   write it down?
2. Play again **without** the transcript. Does it sound like the speaker, or like a
   generic Swahili voice?
3. Compare `unseen_vocab`. If the fine-tune only wins on training sentences, you are
   overfitting — move to an earlier step.
4. Check drift: `long_form` should end, not loop.

There is no automatic metric that decides this for you. WER/CER via an ASR judge
(Whisper or `msingiai/sauti-asr`) is a useful *sanity* number — it catches mangled words
— but it cannot hear an accent, so it never replaces step 1–4.

### 5.3 Progress: what you should see

Training is ~35–55 minutes; silence is not a feature. There are three layers of feedback:

**1. The driver line** (printed by `sheng-chatterbox train`, every 10 s, works even when
the trainer's own output is redirected to `train.log`):

```
[train] ████████░░░░░░░░░░░░░░░░ 214/600  36% · loss 1.9421 · 4.21 s/step · eta 27m 05s
```

**2. The live bar inside the trainer** (steps, loss, ETA; on when stderr is a terminal,
`--progress on|off|auto` to force it):

```
[train] steps:  52%|███████████████░░░░░░░░░| 312/600 [21:47<20:06, 4.19s/step, loss=1.8412, speech=0.9021]
```

**3. The featurisation bar, before step 1** — the first epoch is where a fine-tune *looks*
dead, because every clip has to pass through the S3 tokenizer and voice encoder first:

```
[train] featurising clips: 100%|████████████████████████| 38/38 [01:12<00:00, 1.90s/clip]
[train] featurised 38/38 clips in 71.9s
```

Same for the data stage (`[data] 16 kHz wavs: 100%|…`). Bars are cached/precomputed, so a
resume is instant there. In a log file or CI, set `SHENG_NO_PROGRESS=1` (or
`SHENG_PROGRESS=1` to force them on when stdout is piped, e.g. some notebooks).

### 5.4 Interactive A/B

Every UI in this repo has a **Compare** tab: one sentence, both voices, one click.
That is the demo you show people — the difference is obvious within two seconds.

---

---

## 6. Hugging Face hosting

Two artefacts: a **model repo** (weights) and a **Space** (the UI). Both are free.

### 6.1 Upload the model

```bash
pip install -U huggingface_hub
hf auth login          # WRITE token from hf.co/settings/tokens
```

Then, from Colab right after `sheng-chatterbox export` (notebook cell 10 does this):

```python
from huggingface_hub import HfApi

api, repo = HfApi(), "your-user/chatterbox-sheng"
api.create_repo(repo, repo_type="model", exist_ok=True)
api.upload_folder(
    folder_path="/content/drive/MyDrive/chatterbox-sheng/export/latest",
    repo_id=repo, repo_type="model",
    commit_message="Chatterbox T3 fine-tune for Sheng",
)
# ship the RAW T3 too, so the hosted copy can A/B against the untouched model
api.upload_file(
    path_or_fileobj="/content/drive/MyDrive/chatterbox-sheng/pretrained/chatterbox/t3_mtl23ls_v2.safetensors",
    path_in_repo="t3_mtl23ls_v2.safetensors", repo_id=repo, repo_type="model",
)
```

The repo should end up with `t3_cfg.safetensors` (fine-tuned), `ve.pt`, `s3gen.pt`,
the tokenizer JSON, `t3_mtl23ls_v2.safetensors` (raw), `samples/*.wav` and a model card
(cell 10 writes the card).

Load it from anywhere — **and note the version trap**:

```python
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from huggingface_hub import snapshot_download

d = snapshot_download("your-user/chatterbox-sheng")

# chatterbox-tts builds that accept t3_model= (the new ones):
model = ChatterboxMultilingualTTS.from_local(d, "cuda", t3_model="t3_cfg.safetensors")

# 0.1.7 from PyPI does NOT have that argument - load the base model, then swap:
model = ChatterboxMultilingualTTS.from_local(d, "cuda")
from safetensors.torch import load_file
model.t3.load_state_dict(load_file(f"{d}/t3_cfg.safetensors"), strict=True)

model.prepare_conditionals("six-seconds-of-the-voice.wav", exaggeration=0.5)
wav = model.generate("Sasa wewe, unajua vile mambo iko.", language_id="sw",
                     exaggeration=0.5, cfg_weight=0.5, temperature=0.8)
```

Everything in this repo goes through `sheng_chatterbox.loader.load_multilingual()`, which
asks the installed class whether it supports `t3_model=` and falls back to the swap above,
so the pipeline works on both. If you write your own loading code, copy that pattern.

### 6.2 Publish the Space (a UI people can click)

```bash
cd deploy/hf_space                      # app.py + requirements.txt + README.md
cp -r ../../app ./app                   # the Space imports the same UI package
hf repo create sheng-tts --repo-type space --space-sdk gradio
hf upload sheng-tts . . --repo-type space
```

Set these in **Settings → Variables**:

| variable | value |
|---|---|
| `SHENG_HF_REPO` | `your-user/chatterbox-sheng` |
| `SHENG_DEVICE` | `cuda` (GPU Space) or `cpu` (free; ~20–40 × slower than real time) |

A free CPU Space renders a short sentence in roughly 20–60 s — fine for a demo link,
painful for real use. That is exactly why the Modal option below exists.

---

## 7. Deploy on Modal

A real GPU that scales to zero — the right home for a demo you show once a week.
`deploy/modal_app.py` is complete and caches weights in a **Modal Volume**, so a cold
start reads from disk instead of re-downloading 3 GB.

```bash
pip install modal
modal setup                              # browser login, once
modal run deploy/modal_app.py::prepare   # base model + your HF T3 -> Volume
modal serve deploy/modal_app.py          # dev URL with hot reload
modal deploy deploy/modal_app.py         # permanent URL
```

One container, `gpu="T4"`, `min_containers=0`, 5-minute warm tail:

| route | what |
|---|---|
| `/ui` | the Gradio app (Speak + Compare) |
| `/health` | device, model dir, variants present, what is loaded |
| `/voices` | `ft` (fine-tune) and `base` (raw) |
| `/prompts` | the five demo sentences |
| `/generate` | `POST {"text","variant","exaggeration","cfg_weight","temperature","language_id"}` → `audio/wav` |
| `/compare` | same body → JSON with base64 WAVs for both voices |

```bash
URL=https://<workspace>--sheng-tts-web.modal.run

curl -sS "$URL/health"

curl -sS "$URL/generate" -H 'Content-Type: application/json' \
  -d '{"text":"Sasa wewe, unajua vile mambo iko.","variant":"ft"}' -o sheng.wav

curl -sS "$URL/compare" -H 'Content-Type: application/json' \
  -d '{"text":"Honestly speaking, hiyo meeting ilikuwa too long."}'
```

The first request after idle takes ~30–60 s (boot + weight load), then it stays warm for
`scaledown_window`. Private weights repo? Create a Modal secret named `huggingface` with
`HF_TOKEN` — the app picks it up automatically.

**Cost sanity check:** T4 is billed per second; a 10-minute demo plus the 5-minute warm
tail costs about as much as a coffee. `min_containers=0` means you never pay for idle.

---

## 8. The three test UIs

The same `app/ui.py` runs in all three places — one design, three hosts.

| where | how | good for |
|---|---|---|
| **Colab** | notebook cell 11: `python -m app.ui --model-dir ... --share` | testing right after training; `share=True` gives a temporary public link |
| **HF Space** | `deploy/hf_space/` | a permanent link anyone can open, free (CPU is slow) |
| **Modal** | `deploy/modal_app.py` → `/ui` | a fast, real GPU; also gives you the HTTP API |
| **local** | `python -m app.ui --model-dir ./model` | working offline on your own machine |

Every version has the same three tabs:

* **Speak** — text, voice (fine-tune / raw), reference clip, and the three knobs.
* **Compare** — one sentence rendered by both models at once. This is the proof.
* **How this model was made** — the frozen/trained table and the one-command recipe.

Notebook users can skip the browser entirely:

```python
from app.engine import TTSEngine
from IPython.display import Audio, display

engine = TTSEngine("/content/drive/MyDrive/chatterbox-sheng/export/latest")
for key, (sr, audio) in engine.compare("Sasa wewe, unajua vile mambo iko.").items():
    print(key)
    display(Audio(audio, rate=sr))
```

---

## 9. Other Kenyan languages

The pipeline is language-agnostic; what changes is the **script**, the **tokenizer
coverage** and the **amount of data**.

| language | script | `language_id` | notes |
|---|---|---|---|
| Sheng (this repo) | Latin, Swahili + English | `sw` | code-switching is the hard part; the grapheme tokenizer already covers it |
| Swahili (standard) | Latin | `sw` | easiest case — mostly a voice/accent fine-tune |
| Kikuyu, Kamba, Luhya, Kisii, Meru, Kalenjin, Maasai, Somali, Turkana | Latin (mostly) | `sw` works as a proxy, or the closest of the 23 | plain Latin graphemes; expect 30–60 min of audio for a usable voice |
| Amharic, Tigrinya | Ge'ez script | not in the 23 | needs a tokenizer extension — the real research problem |
| Arabic-script Somali | Arabic | `ar` exists | decent starting point |

Practical rules:

1. **Start with `language_id="sw"`** for any Latin-script Kenyan language. It is the
   closest supported language and the tokenizer reads the characters correctly. The
   fine-tune moves the acoustics toward your speaker's language.
2. **30 minutes minimum, 2–5 hours is comfortable.** Below ~15 minutes you will hear the
   base model's accent leaking through on new text.
3. **One speaker per checkpoint.** Chatterbox clones from a reference clip, so mixing
   speakers only teaches mush — train one voice per run (`--run kikuyu_<speaker>`).
4. **Keep transcripts verbatim**, including loanwords and code-switches.
5. **Sheng specifics:** English content words inside Swahili grammar. Write them the way
   your speaker says them (`si serious`, `kumean`), not the dictionary spelling.
6. **Evaluate with `unseen_vocab` prompts you write yourself** — that is the only test
   that catches memorisation in a low-resource language.

---

## 10. Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `CUDA out of memory` | batch too big for 16 GB | `--profile t4 --allow-small-gpu`; stop the UI before training |
| `profile 't4' needs --allow-small-gpu` | guard rail | add the flag |
| `TypeError: from_local() got an unexpected keyword argument 't3_model'` | PyPI `chatterbox-tts` 0.1.7 has no `t3_model=`; later wheels do | already fixed: everything calls `sheng_chatterbox.loader.load_multilingual()` (loads the base model, then swaps the T3). Custom code: see §6.1 |
| looks frozen at step 0 | featurising the dataset (1–2 min) or downloading weights | watch the `featurising clips` bar; `sheng-chatterbox check` does this before training starts |
| `check` fails on `train-step` | gradient/optimizer problem: NaN loss or weights not changing | read `artifacts/preflight/report.md`; if loss is NaN use `--learning-rate 2e-5` |
| `torch` broken after install | `pip install chatterbox-tts` replaced CUDA torch | `Runtime → Restart session`, then `sheng-chatterbox env` |
| loss flat ≈ 7 | LR too high, or WAVs/transcripts unusable | `--learning-rate 2e-5`, read `data/data_report.md` |
| loss drops then audio gets worse | overfitting | `eval --step <earlier>`, fewer steps, more data |
| sounds like the speaker but ignores new text | memorisation | earlier checkpoint — always keep the generalising one |
| audio is noise / silence | wrong `language_id`, or no reference clip | `language_id="sw"`, a clean 6–10 s reference |
| voice changes between runs | `exaggeration` differs from training | keep `0.5` everywhere |
| stall at "loading model" | Drive is slow / re-downloading | weights are cached in `artifacts/pretrained`; do not `--force` |
| Drive full | checkpoints accumulate | `--keep-last 2`, delete old `step_*` dirs |
| `HF_TOKEN` errors on Modal | private repo | secret named `huggingface` with `HF_TOKEN` |

---

## 11. Cost, time, limits, ethics

| item | cost | time |
|---|---|---|
| Free Colab T4, full run | $0 | ~50–70 min end to end |
| Colab L4 / A100 (same recipe, `--profile l4`/`a100`) | ~$1–3 of compute units | ~25–40 min |
| HF model repo (1.7 GB) + CPU Space | $0 | – |
| Modal demo (T4, scale to zero) | cents per session | ~45 s cold start |
| Storage | Drive ~6 GB (3 checkpoints + export) | – |

**Honest limits of a 21-minute fine-tune**

* One speaker, one register. It will not generalise to other voices — that is
  `prepare_conditionals(ref_clip)`'s job, and it works best on voices near the data.
* Long text drifts. Split into sentences; the UI already keeps prompts short.
* English-only text is *acceptable*, not good — it was tuned for Sheng.
* Numbers, acronyms and names are grapheme-level guesses. Normalise text
  (`M-Pesa` → `em pesa`) before sending it if pronunciation matters.

**Ethics and legal**

* Chatterbox is **MIT** licensed (code and weights) and its output carries a
  **Perth imperceptible watermark** — do not remove it.
* Only clone voices you have **written permission** to clone. A celebrity voice is a
  likeness right, not a public dataset. If you cannot show consent, do not ship it.
* Say "synthetic" somewhere in the product. It is cheap, and it is honest.
* Dataset licences travel with the data: check `lyle-mlengineer/kenyan-celebs` terms
  before commercial use.

---

## Credits

* Model: [Resemble AI Chatterbox](https://github.com/resemble-ai/chatterbox) (MIT).
* Dataset: [`lyle-mlengineer/kenyan-celebs`](https://huggingface.co/datasets/lyle-mlengineer/kenyan-celebs).
* Fine-tuning approach: the `stlohrey/chatterbox-finetuning` / `gokhaneraslan` school of
  T3-only fine-tunes, plus the CoRal fork's preprocess/train/eval split.
* Regional standard this recipe aims at: [MsingiAI](https://www.msingiai.com) Sauti.
* Presentation: `slides/` (PPTX, PDF, DOCX handbook) — the same material, taught aloud.

## Licence

Code in this repo: MIT. The model weights you produce are your responsibility — see
the ethics section.
