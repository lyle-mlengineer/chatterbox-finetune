"""Slides 25–49: fine-tuning, the recipe, proof, shipping, next steps."""

from __future__ import annotations

from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

import content as C
from build_deck import CW, H, M, W, bullets, connector, rect, text


def build_part2(d) -> None:
    # ========================================================= 04 FINE-TUNING
    d.section("04", "Fine-tuning", "What it actually changes, what you should freeze, and the one failure "
                                   "mode that will catch you.")

    s = d.new()
    d.chrome(s, "04 · Fine-tuning", "Pre-training builds the language; fine-tuning redirects it")
    d.table(s, M, 1.85, [2.9, 4.4, 4.59], [
        ["", "Pre-training", "Fine-tuning (this repo)"],
        ("Data", "0.5 M hours of speech, unlabelled", "21 minutes of Sheng, with transcripts"),
        ("Goal", "learn speech and language in general", "one voice, one accent, one register"),
        ("Compute", "thousands of GPUs, months", "one free Colab T4, under an hour"),
        ("Cost", "out of reach for a student", "a cup of tea"),
        ("Who", "the model publisher", "you"),
        ("Risk", "does not apply to you", "overfitting, and only overfitting"),
    ], size=13, row_h=0.66, colors=[C.INK, C.SLATE, C.GREEN_DARK])
    text(s, M, 6.0, CW, 0.9,
         "Fine-tuning does not add knowledge from nothing: it moves a model that already speaks Swahili "
         "toward your 21 minutes of evidence. That is why small data can work at all — and why it stops "
         "working so quickly.",
         size=13, color=C.INK, line_spacing=1.3)

    s = d.new()
    d.chrome(s, "04 · Fine-tuning", "Three ways to fine-tune, and the honest trade-offs")
    d.table(s, M, 1.85, [2.5, 3.4, 2.6, 3.39], [
        ["Method", "What trains", "Memory", "Use it when"],
        ("Full fine-tune", "every T3 weight (≈0.5 B)", "16 GB+ / fp16", "you have one target and want the best result — this repo"),
        ("LoRA", "small low-rank matrices added to attention", "8–10 GB", "many experiments, or a 24 GB card shared with others"),
        ("Adapters / prefix", "a few injected layers or vectors", "lowest", "many languages, one backbone, fast switching"),
    ], size=12.5, row_h=0.95, colors=[C.INK, C.SLATE, C.SLATE, C.GREEN_DARK])
    bullets(s, M, 5.4, CW, 1.5, [
        "We choose full fine-tuning because the job is narrow (one voice, one language pair), the model is "
        "small (0.5 B), and it fits a free T4 in fp16 with batch 2 × 4.",
        "LoRA is the rational next step once the data is right and you want 10× more experiments.",
    ], size=12.5, gap=8)

    s = d.new()
    d.chrome(s, "04 · Fine-tuning", "The freeze list: what you must not touch")
    items = [
        ("ve.pt", "voice encoder", "Frozen — the voice arrives as a 6-second reference clip, not as weights.", C.RED),
        ("t3_cfg.safetensors", "T3 language model", "TRAINED — this is where accent, rhythm and language live.", C.GREEN),
        ("s3gen.pt", "vocoder", "Frozen — guarantees the audio quality of the base model.", C.RED),
        ("tokenizer json", "grapheme tokenizer", "Frozen — Swahili (sw) is already inside the 23 languages.", C.RED),
    ]
    y = 1.9
    for name, role, note, color in items:
        rect(s, M, y, CW, 1.02, fill=C.MIST if color is not C.GREEN else "EAF7F1",
             shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
        rect(s, M, y, 0.075, 1.02, fill=color)
        text(s, M + 0.32, y + 0.17, 3.5, 0.34, name, size=13.5, color=C.INK, bold=True, font="Consolas")
        text(s, M + 0.32, y + 0.56, 3.5, 0.34, role, size=10.5, color=C.SLATE)
        text(s, M + 4.1, y + 0.28, CW - 4.5, 0.6, note, size=12.5, color=C.INK, line_spacing=1.2)
        y += 1.16
    text(s, M, 6.55, CW, 0.5,
         "One line of the recipe does all of this:  model.t3.train();  [ve, s3gen].eval() and requires_grad_(False).",
         size=11.5, color=C.SLATE, font="Consolas")

    s = d.new()
    d.chrome(s, "04 · Fine-tuning", "Data is the model: what “good” looks like for TTS")
    bullets(s, M, 1.95, CW * 0.53, 4.4, [
        "One speaker per run. Mixing voices teaches mush — train one voice per checkpoint.",
        "Verbatim transcripts, including the English words and the way they are spelled in Sheng "
        "(“si serious”, “kumean”).",
        "Clean but not scrubbed: room noise the model can ignore beats aggressive denoising that eats "
        "consonants.",
        "16 kHz mono, one clip per utterance, 3–30 seconds — long clips cost VRAM, short clips cost context.",
    ], size=13.5, gap=12)
    rect(s, M + 6.5, 1.95, CW - 6.5, 2.3, fill=C.INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, M + 6.8, 2.15, CW - 7.1, 0.3, "THE RULE OF THUMB", size=10, color=C.GREEN, bold=True, spacing=1.2)
    text(s, M + 6.8, 2.5, CW - 7.1, 1.6,
         "15 min: it works, you can hear the accent.\n30–60 min: comfortable.\n3 h+: genuinely good.\n"
         "Below 15 min: the base accent leaks.",
         size=13, color="D7DEE8", line_spacing=1.5)
    rect(s, M + 6.5, 4.45, CW - 6.5, 1.9, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, M + 6.8, 4.65, CW - 7.1, 1.5,
         "Our dataset: 42 clips × ~30 s ≈ 21 min, one speaker (“abel”), Sheng — the minimum honest size for "
         "a demo you can defend.", size=12.5, color=C.INK, line_spacing=1.3)

    s = d.new()
    d.chrome(s, "04 · Fine-tuning", "The failure mode: overfitting, and how you will recognise it")
    rect(s, M, 1.95, 5.4, 3.4, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, M + 0.3, 2.15, 5.0, 0.3, "TRAIN LOSS FALLS · VAL LOSS RISES", size=10, color=C.SLATE,
         bold=True, spacing=1.2)
    pts_train, pts_val = [], []
    for i in range(60):
        t = i / 59
        pts_train.append((M + 0.4 + t * 4.6, 4.55 - 1.85 * (1 - 0.86 ** (t * 11))))
        pts_val.append((M + 0.4 + t * 4.6, 4.6 - 1.5 * (1 - 0.9 ** (t * 7)) + 1.35 * max(0, t - 0.55) ** 2))
    for pts, color in ((pts_train, C.GREEN), (pts_val, C.RED)):
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            connector(s, x1, y1, x2, y2, color=color, width=1.8, arrow=False)
    text(s, M + 0.45, 4.62, 4.4, 0.3, "steps →", size=9, color=C.SLATE)
    text(s, M + 0.45, 2.5, 0.4, 2.0, "loss", size=9, color=C.SLATE)
    bullets(s, M + 6.0, 1.95, CW - 6.0, 4.4, [
        "Symptoms: great on dataset sentences, ignores new text; repeats phrases; audio loops or drags.",
        "Why: 0.5 B parameters can memorise 21 minutes several times over, and will.",
        "Fix 1 — take an earlier checkpoint: `eval --step 400`. The generalising one is rarely the last one.",
        "Fix 2 — fewer steps, or LR 2e-5, or more data.",
        "Fix 3 — hold out real clips and watch the validation loss, not the training loss.",
    ], size=13, gap=10)

    d.statement("Freeze what you cannot afford to break.",
                "The vocoder stays untouched, so a bad fine-tune sounds wrong — never broken. "
                "That is what makes iterating on small data safe.",
                note="Chatterbox · ve + s3gen frozen, T3 trained")

    # ============================================================ 05 THE RECIPE
    d.section("05", "The recipe", "A Msingi-style Sheng voice, on a free T4, in seven commands you can "
                                  "actually type.")

    s = d.new()
    d.chrome(s, "05 · The recipe", "Six stages, each one resumable")
    step_h = 0.74
    for i, (name, detail) in enumerate(C.PIPELINE):
        y = 1.85 + i * (step_h + 0.14)
        rect(s, M, y, 0.62, step_h, fill=C.INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
        text(s, M, y + 0.19, 0.62, 0.36, f"{i + 1}", size=15, color="FFFFFF", bold=True,
             align=PP_ALIGN.CENTER)
        text(s, M + 0.85, y + 0.06, 1.75, 0.34, name, size=14, color=C.INK, bold=True)
        text(s, M + 2.75, y + 0.08, CW - 2.9, 0.6, detail, size=12.5, color=C.SLATE, line_spacing=1.15)
    text(s, M, 6.72, CW, 0.4,
         "Every stage writes to Drive and is skipped (or resumed) on a re-run — the notebook equivalent of a "
         "save button.", size=11, color=C.SLATE, italic=True)

    s = d.new()
    d.chrome(s, "05 · The recipe", "The dataset: small, real, code-switched")
    d.table(s, M, 1.85, [3.1, 8.79], [
        ["Property", "Value"],
        ("Source", "lyle-mlengineer/kenyan-celebs (Hugging Face datasets)"),
        ("Size", "42 clips × ~30 s ≈ 21 minutes"),
        ("Speakers", "one — “abel”"),
        ("Language", "Sheng: Swahili grammar, English content words"),
        ("On disk", "16 kHz mono PCM16 WAVs, rebuilt from the source audio"),
        ("Split", "38 train / 4 held out (held-out = unseen speech)"),
        ("Transcripts", "kept word-for-word — never “tidied”"),
        ("Validation", "clips, sample rates, durations and code-switch share written to data_report.md"),
    ], size=12.5, row_h=0.52)
    text(s, M, 6.35, CW, 0.8,
         "Do not slice clips unless you have forced alignment: a slightly wrong transcript teaches a wrong "
         "pronunciation, which is far worse than a long clip.", size=12.5, color=C.SLATE, line_spacing=1.3)

    s = d.new()
    d.chrome(s, "05 · The recipe", "One training example, exactly what the model sees")
    d.table(s, M, 1.83, [3.6, 4.1, 4.19], [
        ["Tensor", "Shape", "Meaning"],
        ("text_tokens", "[START] …text… [STOP]", "grapheme ids, language “sw”"),
        ("speech_tokens", "[START] …S3 ids… [STOP]", "the answer T3 must predict"),
        ("t3_cond_speaker_emb", "[256] float32", "who is talking (voice encoder)"),
        ("t3_cond_prompt_speech_tokens", "[150]", "the “how”: first 6 s of the clip"),
        ("t3_cond_emotion_adv", "scalar", "exaggeration, 0.5 = neutral"),
    ], size=12.5, row_h=0.66, colors=[C.INK, C.SLATE, C.GREEN_DARK])
    bullets(s, M, 5.6, CW, 1.3, [
        "Featurisation is cached as .npz keyed by file + transcript + settings, so a re-run takes seconds "
        "and fixing one transcript invalidates only that clip.",
        "This is the *same* structure generation uses at inference — no train/serve skew.",
    ], size=12.5, gap=8)

    s = d.new()
    d.chrome(s, "05 · The recipe", "Hyperparameters on a T4 (and why each one)")
    d.table(s, M, 1.83, [3.05, 4.0, 4.84], [["Knob", "T4 value", "Why"], *C.HYPERPARAMS],
            size=12, row_h=0.41)
    text(s, M, 6.5, CW, 0.6,
         "Effective batch is 8 on T4, L4 and A100 alike, so “600 steps” means the same thing on every GPU "
         "you might borrow.", size=12, color=C.SLATE)

    s = d.new()
    d.chrome(s, "05 · The recipe", "The commands")
    d.code(s, M, 1.85, CW, [
        ("git clone https://github.com/lyle-mlengineer/chatterbox-finetune && cd chatterbox-finetune", "comment"),
        ("pip install -e .", "cmd"),
        ("sheng-chatterbox env                     # torch + chatterbox-tts + Drive, pinned", "cmd"),
        ("sheng-chatterbox data                    # 42 clips -> 16 kHz wavs -> manifests", "cmd"),
        ("sheng-chatterbox model                   # base snapshot (ve, s3gen, t3, tokenizer)", "cmd"),
        ("sheng-chatterbox train --profile t4 --allow-small-gpu --dry-run    # 1 batch, check VRAM", "cmd"),
        ("sheng-chatterbox check                   # TEST: generate + 3 real optimizer steps", "cmd"),
        ("sheng-chatterbox train --profile t4 --allow-small-gpu --steps 600 --max-hours 2.5", "cmd"),
        ("sheng-chatterbox eval --ab               # same 5 prompts, raw vs fine-tuned", "cmd"),
        ("sheng-chatterbox export                  # loadable model dir + zip + samples", "cmd"),
        ("python -m app.ui --model-dir <export dir> --share    # talk to it", "cmd"),
    ], size=12, title="colab · python 3.10+ · one GPU")
    bullets(s, M, 5.25, CW, 1.9, [
        "`check` first: it generates one sentence with the **raw** model (your “before” audio) and runs real "
        "optimizer steps — so a broken setup never costs an hour.",
        "Then `--dry-run`, which featurises one batch and prints tensor shapes and peak VRAM.",
        "Disconnected? Re-run `env` then `train`: it resumes from `latest/`, losing at most 100 steps.",
    ], size=12.5, gap=8)

    s = d.new()
    d.chrome(s, "05 · The recipe", "Colab realities nobody warns you about")
    cards = [
        ("The session dies", "free T4 sessions end without warning. Checkpoints every 100 steps, `latest/` "
                             "refreshed each save, resume by re-running the same command.", C.GREEN),
        ("Torch gets replaced", "`pip install chatterbox-tts` pulls its own torch and breaks CUDA. `env` "
                                "installs with `--no-deps` and keeps Colab's build.", C.RED),
        ("Drive is slow", "3 GB of weights over Drive is minutes, not seconds — download once into "
                          "`artifacts/pretrained` and never `--force`.", C.AMBER),
        ("VRAM is 16 GB", "bf16 does not exist on Turing. fp16 + batch 2 × accum 4 + grad clip 1.0 is the "
                          "configuration that fits.", C.BLUE),
    ]
    cw = (CW - 0.36) / 2
    for i, (title, body, color) in enumerate(cards):
        x = M + (i % 2) * (cw + 0.36)
        y = 1.9 + (i // 2) * 2.28
        rect(s, x, y, cw, 2.05, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
        rect(s, x, y, 0.07, 2.05, fill=color)
        text(s, x + 0.3, y + 0.22, cw - 0.6, 0.35, title, size=15, color=C.INK, bold=True)
        text(s, x + 0.3, y + 0.68, cw - 0.6, 1.2, body, size=12.5, color=C.SLATE, line_spacing=1.3)

    s = d.new()
    d.chrome(s, "05 · The recipe", "The Msingi-style playbook")
    principles = [
        ("Swahili is the matrix, English is embedded", "Not translation. Code-switching is how people speak; "
                                                      "Sheng is the hardest, most useful version of that test.", C.GREEN),
        ("Train small, evaluate brutally", "21 minutes and 600 steps, judged by listening to held-out prompts "
                                           "against the raw model — not by a loss curve.", C.BLUE),
        ("Own the whole path", "Data → fine-tune → A/B → Hub → Modal. Reproducible, replaceable, yours.", C.AMBER),
    ]
    y = 1.9
    for name, body, color in principles:
        rect(s, M, y, CW * 0.62, 1.24, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
        rect(s, M, y, 0.07, 1.24, fill=color)
        text(s, M + 0.3, y + 0.18, CW * 0.58, 0.34, name, size=14, color=C.INK, bold=True)
        text(s, M + 0.3, y + 0.58, CW * 0.58, 0.6, body, size=12, color=C.SLATE, line_spacing=1.25)
        y += 1.4
    rect(s, M + CW * 0.66, 1.9, CW * 0.34, 3.9, fill=C.INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, M + CW * 0.66 + 0.3, 2.1, CW * 0.3, 0.3, "WHERE THE TWO DIFFER", size=9.5, color=C.GREEN,
         bold=True, spacing=1.1)
    text(s, M + CW * 0.66 + 0.3, 2.5, CW * 0.3, 3.1,
         "MsingiAI's released models are trained at scale — hundreds of hours, larger budgets.\n\n"
         "This recipe is deliberately the one-hour version: same principles, same evaluation discipline, "
         "a dataset a student can download and a T4 a student can borrow.",
         size=11.5, color="C3CDDA", line_spacing=1.45)
    text(s, M, 6.05, CW * 0.62, 0.6,
         "Pipelines like this are how “African languages are hard” turns into “African languages are "
         "underfunded”.", size=12, color=C.SLATE, italic=True)

    # ================================================================ 06 PROOF
    d.section("06", "Proof", "The only question that matters: does the fine-tune actually sound like Sheng, "
                             "on text it has never seen?")

    s = d.new()
    d.chrome(s, "06 · Proof", "An A/B that is fair by construction")
    bullets(s, M, 1.95, CW * 0.55, 4.3, [
        "Same five prompts, same reference clip, same knobs (exaggeration 0.5, cfg 0.5, temperature 0.8).",
        "Only the T3 file changes: `t3_mtl23ls_v2.safetensors` (raw) vs `t3_cfg.safetensors` (fine-tuned).",
        "Every render is logged with audio seconds and RTF (wall time ÷ audio time), so you also learn "
        "what it costs.",
        "Outputs land side by side: `base__<prompt>.wav` and `step_0000400__<prompt>.wav`.",
    ], size=13.5, gap=12)
    d.code(s, M + 6.35, 1.95, CW - 6.35, [
        ("$ sheng-chatterbox eval --ab", "comment"),
        ("[eval] loading base model for A/B", "out"),
        ("[eval] base: sheng_casual (66 chars)", "out"),
        ("[eval] step_0000400: sheng_casual", "out"),
        ("... 10 wavs + eval.json + eval.md", "out"),
        ("", "out"),
        ("# later: --step 400 for an earlier one", "comment"),
    ], size=11, title="the whole comparison")
    text(s, M + 6.35, 5.6, CW - 6.35, 1.2,
         "The Compare tab in every UI runs the same experiment interactively, one sentence at a time.",
         size=12, color=C.SLATE, line_spacing=1.3)

    s = d.new()
    d.chrome(s, "06 · Proof", "The five prompts, and what each one probes")
    d.table(s, M, 1.83, [2.05, 6.3, 3.54], [["Prompt", "Text", "What it tests"], *C.EVAL_PROMPTS],
            size=11.5, row_h=0.78, colors=[C.INK, C.SLATE, C.GREEN_DARK])
    text(s, M, 6.4, CW, 0.6,
         "`unseen_vocab` is the honest one: if the fine-tune only wins on sentences it memorised, it has "
         "not learned Sheng.", size=12.5, color=C.SLATE)

    s = d.new()
    d.chrome(s, "06 · Proof", "How to listen like a reviewer (there is no shortcut)")
    steps = [("1", "With the transcript", "Play it while reading. Could a Nairobi listener write it down?"),
             ("2", "Without the transcript", "Does it sound like the speaker, or like generic Swahili?"),
             ("3", "The unseen-vocab clip", "If it wins only on training sentences, you are overfitting."),
             ("4", "The long clip", "It must end, not loop. Drift is the first thing to break.")]
    for i, (num, head, body) in enumerate(steps):
        y = 1.9 + i * 1.06
        rect(s, M, y, 0.5, 0.5, fill=C.GREEN, shape=MSO_SHAPE.OVAL)
        text(s, M, y + 0.1, 0.5, 0.3, num, size=13, color="FFFFFF", bold=True, align=PP_ALIGN.CENTER)
        text(s, M + 0.7, y + 0.02, 3.4, 0.34, head, size=13.5, color=C.INK, bold=True)
        text(s, M + 0.7, y + 0.38, 4.9, 0.5, body, size=11.5, color=C.SLATE, line_spacing=1.15)
    rect(s, M + 6.35, 1.9, CW - 6.35, 4.35, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, M + 6.65, 2.1, CW - 6.95, 0.3, "WHAT A METRIC CAN AND CANNOT DO", size=10, color=C.SLATE,
         bold=True, spacing=1.2)
    bullets(s, M + 6.65, 2.5, CW - 6.95, 3.5, [
        "CER/WER via an ASR judge (Whisper, sauti-asr) catches mangled words — useful, cheap, automatable.",
        "No metric hears an accent. WER can be perfect while the voice sounds foreign.",
        "Report both, and say which one decided your checkpoint.",
    ], size=12, gap=9, marker="·")

    # =============================================================== 07 SHIP
    d.section("07", "Ship it", "Export one directory, host it on Hugging Face, serve it on Modal — and keep "
                               "the A/B in the product.")

    s = d.new()
    d.chrome(s, "07 · Ship it", "Export is copying files, because only one file is new")
    d.table(s, M, 1.85, [3.9, 5.4, 2.59], [
        ["File", "What it is", "Size"],
        ("t3_cfg.safetensors", "the fine-tuned T3 (fp16) — the only new thing", "~1 GB"),
        ("ve.pt", "voice encoder, unchanged", "~25 MB"),
        ("s3gen.pt", "vocoder, unchanged", "~700 MB"),
        ("grapheme tokenizer json", "text tokenizer, unchanged", "~1 MB"),
        ("samples/", "the A/B renders, shipped with the weights", "small"),
        ("README.md + load snippet", "so the next person needs no explanation", "small"),
    ], size=12.5, row_h=0.6, colors=[C.INK, C.SLATE, C.SLATE])
    d.code(s, M, 4.35, CW, [
        ("from chatterbox.mtl_tts import ChatterboxMultilingualTTS as TTS", "plain"),
        ("m = TTS.from_local(dir, \"cuda\", t3_model=\"t3_cfg.safetensors\")   # newer wheels", "plain"),
        ("# older wheels (0.1.7) have no t3_model= -> load, then swap the weights:", "comment"),
        ("m = TTS.from_local(dir, \"cuda\"); m.t3.load_state_dict(load_file(...))", "plain"),
        ("m.prepare_conditionals(\"voice.wav\", exaggeration=0.5)", "plain"),
        ("wav = m.generate(text, language_id=\"sw\", cfg_weight=0.5, temperature=0.8)", "plain"),
    ], size=10.5, title="how anyone loads the result (version-safe)")

    s = d.new()
    d.chrome(s, "07 · Ship it", "Hugging Face: one model repo, one Space")
    rect(s, M, 1.9, CW * 0.48, 4.3, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, M + 0.3, 2.1, CW * 0.44, 0.3, "MODEL REPO", size=10, color=C.SLATE, bold=True, spacing=1.2)
    d.code(s, M + 0.22, 2.45, CW * 0.44, [
        ("hf auth login                # WRITE token", "comment"),
        ("api.create_repo(repo, repo_type=\"model\")", "cmd"),
        ("api.upload_folder(folder_path=export,", "cmd"),
        ("                  repo_id=repo, ...)", "cmd"),
        ("# upload the RAW t3 too, for A/B", "comment"),
    ], size=10, )
    text(s, M + 0.3, 4.35, CW * 0.44, 1.6,
         "Ship `t3_cfg.safetensors`, `ve.pt`, `s3gen.pt`, the tokenizer, the raw T3 (so the hosted copy can "
         "compare) and a model card with the honest limits.",
         size=11.5, color=C.INK, line_spacing=1.3)
    rect(s, M + CW * 0.52, 1.9, CW * 0.48, 4.3, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, M + CW * 0.52 + 0.3, 2.1, CW * 0.44, 0.3, "GRADIO SPACE", size=10, color=C.SLATE, bold=True,
         spacing=1.2)
    d.code(s, M + CW * 0.52 + 0.22, 2.45, CW * 0.44, [
        ("hf repo create sheng-tts \\", "cmd"),
        ("  --repo-type space --space-sdk gradio", "cmd"),
        ("hf upload sheng-tts ./deploy/hf_space .", "cmd"),
        ("# variables: SHENG_HF_REPO, SHENG_DEVICE", "comment"),
    ], size=10)
    text(s, M + CW * 0.52 + 0.3, 4.35, CW * 0.44, 1.6,
         "Free CPU is ~20–40× slower than real time — fine for a demo link, painful for real use. A GPU "
         "Space is interactive.",
         size=11.5, color=C.INK, line_spacing=1.3)
    text(s, M, 6.4, CW, 0.5,
         "Both are free, both are public links, and the model card is the only documentation most people "
         "will ever read — write it for the person who finds it in a year.",
         size=12, color=C.SLATE, italic=True)

    s = d.new()
    d.chrome(s, "07 · Ship it", "Modal: a real T4 that scales to zero")
    d.code(s, M, 1.85, CW * 0.55, [
        ("pip install modal && modal setup", "cmd"),
        ("modal run deploy/modal_app.py::prepare", "cmd"),
        ("modal deploy deploy/modal_app.py", "cmd"),
        ("", "out"),
        ("# weights live in a Modal Volume ->", "comment"),
        ("# cold start = disk read, not 3 GB", "comment"),
    ], size=11.5, title="three commands")
    d.table(s, M + CW * 0.58, 1.9, [1.55, 1.55, 2.65], [["Route", "Type", "What"], *C.SHIP_ROUTES],
            size=11.5, row_h=0.56, colors=[C.INK, C.SLATE, C.SLATE])
    text(s, M, 5.1, CW * 0.55, 1.8,
         "One container, gpu=\"T4\", min_containers=0, a 5-minute warm tail. A build of the UI is one "
         "`add_local_dir` away because the app package is the same one Colab uses.",
         size=12, color=C.INK, line_spacing=1.3)
    d.code(s, M + CW * 0.58, 5.0, CW * 0.42 - 0.0, [
        ("curl $URL/compare -d '{\"text\":\"Sasa wewe\"}'", "cmd"),
        ("  -> {\"clips\": {\"base\": ..., \"ft\": ...}}", "out"),
    ], size=9.5)

    s = d.new()
    d.chrome(s, "07 · Ship it", "Three UIs, one implementation")
    d.table(s, M, 1.85, [2.3, 4.6, 4.99], [
        ["Where", "How", "Good for"],
        ("Colab", "`python -m app.ui --share` in the last cell", "testing right after training; temporary public link"),
        ("Hugging Face Space", "deploy/hf_space/", "a permanent link anyone can open, free, slow on CPU"),
        ("Modal", "deploy/modal_app.py → /ui", "a fast GPU demo, plus the HTTP API"),
        ("Local", "`python -m app.ui --model-dir ./model`", "working offline"),
    ], size=12.5, row_h=0.72, colors=[C.INK, C.SLATE, C.SLATE])
    bullets(s, M, 5.05, CW, 1.9, [
        "Speak — text, voice, reference clip and the three knobs.",
        "Compare — one sentence rendered by both models at once. This is the demo.",
        "How this model was made — the frozen/trained table, so nobody has to ask.",
    ], size=13, gap=8)

    # =============================================================== 08 NEXT
    d.section("08", "What's next", "Other Kenyan languages, the honest limits of 21 minutes, and what to do "
                                   "on Monday.")

    s = d.new()
    d.chrome(s, "08 · What's next", "The same pipeline, other Kenyan languages")
    d.table(s, M, 1.83, [3.3, 2.3, 1.2, 5.09], [["Language", "Script", "lang id", "Notes"],
                                                  *C.LANGUAGES], size=12, row_h=0.63,
            colors=[C.INK, C.SLATE, C.GREEN_DARK, C.SLATE])
    text(s, M, 6.4, CW, 0.6,
         "Latin-script languages in the 23-language set are a weekend. Ge'ez needs a tokenizer extension — "
         "that is the actual research problem.", size=12.5, color=C.SLATE)

    s = d.new()
    d.chrome(s, "08 · What's next", "Limits, and the ethics that come with a cloned voice")
    bullets(s, M, 1.95, CW * 0.5, 4.4, [
        "One speaker, one register. Other voices come from `prepare_conditionals()` and work best near the "
        "data.",
        "Long text drifts: split into sentences; the UI already keeps prompts short.",
        "English-only text is acceptable, not good — it was tuned for Sheng.",
        "Numbers, acronyms and names are grapheme guesses: write “em pesa”, not “M-Pesa”, when it matters.",
    ], size=13.5, gap=11)
    rect(s, M + 6.2, 1.95, CW - 6.2, 4.4, fill=C.INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, M + 6.5, 2.15, CW - 6.5, 0.3, "NON-NEGOTIABLE", size=10, color=C.GREEN, bold=True, spacing=1.2)
    bullets(s, M + 6.5, 2.55, CW - 6.8, 3.6, [
        "Written permission for every cloned voice. A celebrity is a likeness right, not a dataset.",
        "Chatterbox output carries a Perth watermark — do not remove it.",
        "Say “synthetic” in the product. It is cheap and it is honest.",
        "Dataset licences travel with the data: check the terms before commercial use.",
    ], size=12, gap=10, marker="·", color="D7DEE8")

    s = d.new()
    d.chrome(s, "08 · What's next", "Monday morning, in order")
    for i, (head, body) in enumerate(C.ROADMAP):
        y = 1.88 + i * 0.83
        text(s, M, y + 0.03, 0.5, 0.34, f"{i + 1}", size=13, color=C.GREEN, bold=True)
        text(s, M + 0.55, y, 3.5, 0.34, head, size=13.5, color=C.INK, bold=True)
        text(s, M + 4.15, y + 0.02, CW - 4.2, 0.55, body, size=12, color=C.SLATE, line_spacing=1.15)

    s = d.new(C.INK)
    text(s, M, 1.55, CW, 0.3, "THE SHORT VERSION", size=10.5, color=C.GREEN, bold=True, spacing=1.6)
    text(s, M, 1.95, CW * 0.85, 2.4,
         "You do not need a research lab to give a Kenyan language a voice. "
         "You need 21 minutes of honest audio, one free GPU, and the discipline to listen "
         "to what you built.",
         size=31, color="FFFFFF", bold=True, line_spacing=1.12)
    rect(s, M, 4.62, 1.6, 0.05, fill=C.GREEN)
    text(s, M, 4.95, CW * 0.6, 1.0,
         "Dataset: lyle-mlengineer/kenyan-celebs  ·  Model: ResembleAI/chatterbox (MIT)\n"
         "Region standard it aims at: MsingiAI Sauti, Nairobi",
         size=12, color="9BA8BA", line_spacing=1.5)
    rect(s, W - M - 3.3, 4.95, 3.3, 0.55, fill=C.GREEN, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.16)
    text(s, W - M - 3.3, 5.09, 3.3, 0.3, "Asante · Karibu kenya.ai", size=12, color="FFFFFF", bold=True,
         align=PP_ALIGN.CENTER)
    d.footer(s, dark=True)
