"""Build the handbook: slides/chatterbox-sheng-handbook.docx (then PDF via LibreOffice).

    python slides/handbook.py

The written companion to the deck: same facts (`content.py`), more prose, and a
glossary, so a beginner can read it cover to cover without a presenter.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import content as C  # noqa: E402
from docx_kit import Handbook  # noqa: E402

OUT = HERE / "chatterbox-sheng-handbook.docx"


def front_matter(h: Handbook) -> None:
    h.cover(
        C.TITLE,
        C.SUBTITLE,
        "A handbook for beginners · AI · speech · transformers · fine-tuning · deployment",
        [
            "Model: Resemble AI Chatterbox (MIT) · Dataset: lyle-mlengineer/kenyan-celebs",
            "Hardware: one free Colab T4 · Output: a Sheng voice you can host and demo",
            "Companion deck: chatterbox-sheng-deck.pptx / .pdf",
            "Region standard it aims at: MsingiAI Sauti, Nairobi",
        ],
    )
    h.page_break()
    h.h1("Contents")
    h.toc()
    h.page_break()

    h.h1("Read this first")
    h.lead(
        "This handbook teaches two things at once: what a modern text-to-speech model actually is, "
        "and how to make one speak a Kenyan language. It assumes no machine-learning background — "
        "every term is defined the first time it appears and again in the glossary — but it never "
        "pretends the work is magic. By the end you will have a fine-tuned model, a fair test that "
        "proves it works, and two places to host it."
    )
    h.h2("What you will be able to do")
    h.bullets([
        "Explain, in plain language, how TTS went from splicing recordings to predicting tokens.",
        "Describe tokenization, embeddings, attention and sampling — and point at each one inside a "
        "real model.",
        "Say precisely what fine-tuning changes, and why this recipe trains 0.5 B parameters and freezes "
        "the rest.",
        "Run the whole pipeline on a free T4 in under an hour, and resume it after a disconnect.",
        "Prove the result: the same sentence, the same knobs, raw model versus fine-tune.",
        "Ship it: Hugging Face model repo, Gradio Space, and a Modal endpoint with a UI and an API.",
    ])
    h.h2("What you need")
    h.bullets([
        "A Google account (for Colab and Drive). A free T4 is enough; an L4 is faster.",
        "A Hugging Face account (free) if you want to publish the model.",
        "A Modal account (free tier) if you want a permanent GPU endpoint.",
        "Comfort with running cells in a notebook. No prior ML required.",
    ])
    h.callout(
        "The one-paragraph version",
        "Chatterbox is three parts: a voice encoder that turns six seconds of audio into a speaker "
        "vector, a 0.5 B language model called T3 that turns text into speech tokens, and a vocoder "
        "(s3gen) that turns those tokens into a waveform. Freeze the first and the last, train only T3 "
        "on 21 minutes of Sheng, and you get a new accent and voice without any risk of degrading audio "
        "quality. That is the entire trick.",
    )


def foundations(h: Handbook) -> None:
    h.page_break()
    h.h1("Foundations: AI, machine learning and a training loop", "01")
    h.lead(
        "Three words get used interchangeably in headlines and mean very different things. Getting them "
        "straight is what lets you read the rest of this handbook without hand-waving."
    )
    h.h2("AI, ML, deep learning")
    h.bullets([
        "Artificial intelligence: the goal — any system that does something we would call smart, from a "
        "chess engine to a spam filter. None of it has to learn.",
        "Machine learning: the method. Instead of writing rules, you show examples and the system finds "
        "the pattern. No examples, no model.",
        "Deep learning: the machinery. Neural networks — millions to billions of numbers arranged in "
        "layers — trained by gradient descent. This is what modern speech and language models are.",
    ])
    h.p("Text-to-speech today sits in deep learning, at the meeting point of language models and audio "
        "codecs. That meeting point is why a recipe like this one is short enough to fit in a notebook.")

    h.h2("The training loop")
    h.p("Every model in this handbook — T3, a chatbot, an image generator — is trained by the same four "
        "steps, repeated until the loss stops improving:")
    h.numbers([
        "Data. Pull a batch of examples. Here: (audio clip, transcript) pairs.",
        "Model. Ask the current weights to predict something. Here: the speech tokens for that transcript.",
        "Loss. Compare the prediction with the truth and reduce the difference to one number.",
        "Update. Nudge every weight slightly in the direction that lowers that number.",
    ])
    h.p(
        "Step 4 is gradient descent: compute the derivative of the loss with respect to every parameter "
        "(the gradient) and take a small step downhill. The step size is the learning rate. Repeat a few "
        "hundred thousand times and the numbers stop being random."
    )
    h.callout(
        "Why loss is the whole game",
        "The loss function defines what “good” means. If it rewards similarity to a reference waveform, "
        "you get a model that copies; if it rewards the right next token, you get a model that speaks. "
        "Bad loss, bad model — there is no way around this, and no amount of compute fixes it.",
    )

    h.h2("Three ways to learn")
    h.table(
        ["Paradigm", "Setup", "Examples"],
        [
            ["Supervised", "every example ships with its answer", "translation, speech recognition, this fine-tune"],
            ["Self-supervised", "the answer is hidden inside the data (predict the next or masked token)",
             "GPT, Llama, Whisper, Chatterbox's T3"],
            ["Reinforcement", "no answer, only a reward signal", "game agents, RLHF alignment"],
        ],
        widths=[3.4, 7.4, 5.6],
    )
    h.p(
        "T3 was pretrained self-supervised on 0.5 million hours of speech: given text, predict the next "
        "speech token. Our fine-tune keeps that objective and simply continues it on 21 minutes of Sheng. "
        "You are not teaching the model language from scratch; you are redirecting something that already "
        "speaks."
    )

    h.h2("Why data, not architecture, is the interesting part")
    h.bullets([
        "A model trained mostly on English audio has never heard M-Pesa, matatu, or a sentence that starts "
        "in Swahili and ends in English. It will read Swahili text with a foreign accent because that is "
        "what it heard.",
        "Low-resource does not mean low-value: hundreds of millions of people speak Swahili, and until "
        "recently almost no MIT-licensed, tunable, locally-owned speech model existed.",
        "What changed: pretrained backbones are good enough that 21 minutes of audio plus one free GPU "
        "produces a voice you can demo, publish and build on.",
    ])
    h.p(
        "MsingiAI, a research group in Nairobi, says this in one line: not translation, understanding. "
        "Their Swahili speech suite (Sauti) is the regional standard this recipe aims at; this handbook is "
        "the same set of principles at a scale a student can run today."
    )


def speech(h: Handbook) -> None:
    h.page_break()
    h.h1("Speech and text-to-speech", "02")
    h.lead(
        "Before you fine-tune anything, it helps to know what the model is looking at: not sound, but "
        "numbers — and then tokens, which are numbers with a vocabulary."
    )

    h.h2("From a wave to a list of numbers")
    h.bullets([
        "Sample rate: audio is measured thousands of times per second. Speech models typically take "
        "16,000 samples per second on the way in; Chatterbox produces 24,000 on the way out.",
        "Frames: models do not look at single samples. They look at short windows (about 20 ms), which is "
        "why a speech codec ends up producing roughly 25 tokens per second of audio.",
        "Mel spectrogram: a time–frequency picture of the audio. For years this was the middle point of "
        "every neural TTS system: text → mel spectrogram → vocoder → waveform.",
        "Neural audio codec: the modern replacement. It compresses audio into a short sequence of discrete "
        "tokens, and it can be inverted back to audio. That is what makes speech look like a language to "
        "a language model.",
    ])

    h.h2("The pipeline every modern TTS shares")
    h.p("Text → tokens → (language model) → speech tokens → (vocoder) → audio, with a separate voice "
        "encoder that answers the question “who is talking?”")
    h.table(
        ["Stage", "Input", "Output", "Chatterbox component"],
        [
            ["Tokenize", "text", "integer ids", "grapheme tokenizer, 23 languages (sw included)"],
            ["Predict", "text ids + speaker vector", "speech tokens at 25/s", "T3 (0.5 B Llama)"],
            ["Vocode", "speech tokens", "24 kHz waveform", "s3gen (flow matching)"],
            ["Identify", "6 s reference clip", "256-d speaker vector", "ve.pt (voice encoder)"],
        ],
        widths=[2.6, 4.3, 4.3, 5.2],
    )

    h.h2("The six families of TTS")
    h.table(["Family", "How it works", "Good at", "Weak at"],
            [list(row) for row in C.TTS_VARIANTS], widths=[3.4, 4.6, 4.0, 4.4])
    h.p(
        "Chatterbox belongs to the last-but-one family: an autoregressive language model over audio-codec "
        "tokens, plus a flow-matching vocoder. The consequence that matters for you is that its language "
        "half trains exactly like a text model — normal learning rates, normal schedulers, normal "
        "checkpointing."
    )

    h.h2("Chatterbox, part by part")
    h.table(["Component", "File", "Job", "Trained here?"], [list(row) for row in C.ANATOMY],
            widths=[3.8, 3.6, 5.8, 3.2])
    h.p(
        "Freezing the vocoder is a guarantee rather than an optimisation: no fine-tune can make the audio "
        "quality worse, because the part that turns tokens into sound is bit-for-bit the original. The "
        "voice itself still comes from a reference clip at inference time, so the fine-tune is teaching "
        "language and delivery, not memorising a person."
    )
    h.callout(
        "The single most useful mental model",
        "Think of T3 as a translator between two alphabets: text letters on one side, speech tokens on "
        "the other. Fine-tuning on Sheng teaches the translation for one speaker; the alphabet (tokenizer) "
        "and the speaker of the audio (vocoder) do not change.",
    )


def transformers(h: Handbook) -> None:
    h.page_break()
    h.h1("LLMs and transformers: four ideas", "03")
    h.lead(
        "Everything a language model does is these four operations, repeated. Once you can picture them, "
        "the hyperparameters in chapter 5 stop looking arbitrary."
    )

    h.h2("1. Tokenization")
    h.p(
        "Text becomes integers. Two styles matter here: sub-word tokenizers (BPE, unigram, sentencepiece) "
        "keep common words whole and split rare ones, giving a finite vocabulary over infinite text; and "
        "grapheme tokenizers, which roughly map characters, so any Latin-script word is representable. "
        "Chatterbox's multilingual text tokenizer is grapheme-based, which is exactly why a Sheng sentence "
        "full of English words does not hit an unknown-token wall."
    )
    h.code([
        'text      "Sasa wewe, unajua vile mambo iko."',
        'tokens    [START] 412 1188 7 9902 33 551 ... [STOP]',
        'speech    [START] ... 25 tokens per second of audio ... [STOP]',
    ], caption="One training example, both sides of the translation")
    h.p(
        "Special tokens mark structure. Our model sees [START] text [STOP] and must produce "
        "[START] speech [STOP]. This is also the most common fine-tuning bug: if your fine-tune's "
        "vocabulary differs from the base model's, pad or trim the embedding matrix before loading, or "
        "`load_state_dict(strict=True)` will refuse the shapes."
    )

    h.h2("2. Embeddings")
    h.p(
        "Each token id indexes into a table and becomes a vector — 1024 to 4096 numbers in practice. The "
        "table is learned alongside everything else, so tokens used in similar contexts end up with "
        "similar vectors. Position information is added too: without it, attention would see a bag of "
        "words. Chatterbox uses rotary embeddings (RoPE), which rotate each vector by its position."
    )
    h.p(
        "Conditioning is embedding-shaped as well. The 256-number speaker vector and the exaggeration "
        "scalar are injected into T3, which is how the same weights can speak in different voices and at "
        "different intensities."
    )

    h.h2("3. Attention")
    h.p(
        "Every token emits a query, a key and a value. The score between two tokens is how well one's "
        "query matches the other's key; the scores are normalised (softmax) and used to mix the values. "
        "That is all attention is — a learned, differentiable lookup."
    )
    h.bullets([
        "Causal masking: positions in the future are set to minus infinity before the softmax, so a token "
        "can only attend to what came before. This is what makes generation possible one token at a time.",
        "Multi-head: 16 to 32 attention heads run in parallel, each free to specialise — one tracks "
        "syntax, another rhythm, another the reference speaker.",
        "Self-attention looks inside one sequence; cross-attention looks at another (the vocoder attends "
        "to the speech tokens while it synthesises audio).",
        "Cost grows with the square of the sequence length. This is why long text drifts, and why the "
        "recipe caps text at 512 tokens and speech at 1024 (about 40 seconds).",
    ])

    h.h2("4. Sampling")
    h.table(["Knob", "What it does", "What it means for speech"],
            [
                ["temperature", "divides logits before softmax: low = greedy, high = adventurous",
                 "0.8 is stable; above roughly 1.1 the model starts to babble"],
                ["top-k / top-p", "discard the improbable tail before sampling", "removes rare-token clicks and pops"],
                ["repetition penalty", "punish tokens already used", "stops the loops long text invites"],
                ["cfg_weight", "blend conditioned and unconditioned predictions",
                 "how hard to follow the text and the reference voice"],
                ["exaggeration", "Chatterbox's emotion scalar, injected as a conditioning vector",
                 "0.5 is the trained value; higher is more dramatic and less stable"],
            ], widths=[3.2, 6.6, 6.6])
    h.callout(
        "Freeze the knobs to review the model",
        "When you compare the raw model against the fine-tune, everything except the weights must be "
        "identical: same reference clip, same exaggeration, same cfg_weight, same temperature. Otherwise "
        "you are comparing settings and calling it a model comparison.",
        color=C.AMBER, fill="FDF6E9",
    )

    h.h2("The transformer block, stacked")
    h.p("Multi-head attention → add & norm → feed-forward MLP → add & norm. Repeat 24–30 times. Residual "
        "connections let gradients reach the bottom of the stack; layer norm keeps the activations sane. "
        "Nothing exotic — the same block, repeated until the model can predict the next token.")


def finetuning(h: Handbook) -> None:
    h.page_break()
    h.h1("Fine-tuning: what it changes", "04")
    h.lead(
        "Fine-tuning is not training a new model and it is not adding facts. It is continuing training "
        "from weights that already work, on a small amount of evidence about one specific thing."
    )
    h.table(["", "Pre-training", "Fine-tuning (this handbook)"],
            [
                ["Data", "0.5 M hours of speech, unlabelled", "21 minutes of Sheng, with transcripts"],
                ["Goal", "speech and language in general", "one voice, one accent, one register"],
                ["Compute", "thousands of GPUs, months", "one free T4, under an hour"],
                ["Who", "the model publisher", "you"],
                ["Main risk", "does not apply to you", "overfitting"],
            ], widths=[3.2, 6.6, 6.6])

    h.h2("Full fine-tune, LoRA, or adapters")
    h.table(["Method", "What trains", "Memory", "Use it when"],
            [
                ["Full fine-tune", "every T3 weight (about 0.5 B)", "16 GB in fp16",
                 "one target, best quality — what this recipe does"],
                ["LoRA", "small low-rank matrices on attention layers", "8–10 GB",
                 "many experiments, or a shared card"],
                ["Adapters / prefix", "a few injected layers or vectors", "lowest",
                 "many languages on one backbone, fast switching"],
            ], widths=[3.4, 5.4, 3.0, 4.6])

    h.h2("The freeze list")
    h.bullets([
        "ve.pt (voice encoder) — frozen. The voice arrives as a six-second reference clip, not as weights.",
        "t3_cfg.safetensors (T3) — trained. Accent, rhythm and language live here.",
        "s3gen.pt (vocoder) — frozen. Guarantees the audio quality of the base model.",
        "The grapheme tokenizer — frozen. Swahili (sw) is already one of its 23 languages.",
    ])
    h.code([
        "model = ChatterboxMultilingualTTS.from_local(pretrained_dir, device, t3_model=...)",
        "for name in (\"ve\", \"s3gen\"):",
        "    module = getattr(model, name)",
        "    module.eval()",
        "    for p in module.parameters(): p.requires_grad_(False)",
        "model.t3.train()                                   # only T3 learns",
    ], caption="Everything the freeze list means, in five lines")

    h.h2("What good training data looks like")
    h.bullets([
        "One speaker per run. Mixing voices teaches an average of everyone — train one voice per checkpoint.",
        "Verbatim transcripts: keep the English words and their Sheng spelling (“si serious”, “kumean”). "
        "Tidying a transcript teaches a wrong pronunciation.",
        "Clean, not scrubbed: room noise the model can learn to ignore is better than aggressive denoising "
        "that eats consonants.",
        "16 kHz mono, one utterance per clip, 3–30 seconds. Long clips cost VRAM; very short clips cost "
        "context.",
        "Split off real held-out clips. Validation loss on unseen speech is the only curve worth reading.",
    ])
    h.callout("How much data is enough",
               "15 minutes: the accent is audible, expect leakage. 30–60 minutes: comfortable. 3 hours or "
               "more: genuinely good. Below 15 minutes you are mostly hearing the base model.",
               color=C.BLUE, fill="EEF4FD")

    h.h2("Overfitting, the one failure mode")
    h.p(
        "Half a billion parameters can memorise 21 minutes of audio several times over, and will if you "
        "let them. The symptoms are consistent: the voice sounds excellent on dataset sentences and "
        "ignores new text; phrases repeat; long clips loop. The validation loss curve is the tell — it "
        "stops falling and starts rising while training loss keeps improving."
    )
    h.numbers([
        "Take an earlier checkpoint. `sheng-chatterbox eval --step 400` and listen. The generalising "
        "checkpoint is rarely the last one.",
        "Lower the learning rate (2e-5) or shorten the run.",
        "Add data. This is the only real fix at scale.",
    ])


def recipe(h: Handbook) -> None:
    h.page_break()
    h.h1("The recipe", "05")
    h.lead(
        "Six stages, each of which can be re-run. Everything lives on Drive, so a Colab disconnect costs "
        "at most a hundred steps."
    )
    h.table(["#", "Stage", "What happens"], [[str(i + 1), name, detail] for i, (name, detail) in enumerate(C.PIPELINE)],
            widths=[1.0, 3.0, 12.2])

    h.h2("Stage 1 · Environment")
    h.code([
        "git clone https://github.com/lyle-mlengineer/chatterbox-finetune && cd chatterbox-finetune",
        "pip install -e .",
        "sheng-chatterbox env        # torch check, chatterbox-tts (--no-deps), Drive mount",
        "sheng-chatterbox doctor     # GPU, deps, model and data in one table",
    ], caption="Terminal")
    h.p(
        "`env` deliberately installs chatterbox-tts with --no-deps. Colab ships its own CUDA build of "
        "torch; a plain `pip install chatterbox-tts` would drag in a different torch and break the GPU. "
        "If that happens anyway: Runtime → Restart session, then run `env` again."
    )

    h.h2("Stage 2 · Data")
    h.table(["Property", "Value"],
            [
                ["Source", "lyle-mlengineer/kenyan-celebs on Hugging Face"],
                ["Size", "42 clips × about 30 s ≈ 21 minutes"],
                ["Speakers", "one, named “abel”"],
                ["Language", "Sheng — Swahili grammar with English content words"],
                ["On disk", "16 kHz mono PCM16 WAVs, rebuilt from the source audio"],
                ["Split", "38 train / 4 held out (held out = unseen speech)"],
                ["Report", "data/data_report.md: durations, sample rates, drops, code-switch share"],
            ], widths=[3.4, 12.8])
    h.code(["sheng-chatterbox data", "sheng-chatterbox data --val-clips 6 --speaker abel   # variants"],
           caption="Terminal")
    h.p(
        "Clips are resampled to 16 kHz mono because that is the rate both the voice encoder and the S3 "
        "tokenizer read. Transcripts are kept word for word; a slightly wrong transcript is worse than a "
        "long clip, so clips are not sliced unless you have forced alignment."
    )

    h.h2("Stage 3 · Base model")
    h.code(["sheng-chatterbox model    # snapshot ve.pt, s3gen.pt, t3_mtl23ls_v2.safetensors, tokenizer"],
           caption="Terminal")

    h.h2("Stage 4 · Featurisation, one training example")
    h.table(["Tensor", "Shape", "Meaning"],
            [
                ["text_tokens", "[START] …text… [STOP]", "grapheme ids with language_id “sw”"],
                ["speech_tokens", "[START] …S3 ids… [STOP]", "the answer T3 must predict"],
                ["t3_cond_speaker_emb", "[256] float32", "who is talking"],
                ["t3_cond_prompt_speech_tokens", "[150] int64", "the first 6 seconds: the “how”"],
                ["t3_cond_emotion_adv", "scalar float32", "exaggeration, 0.5 = neutral"],
            ], widths=[5.4, 4.6, 6.2])
    h.p(
        "These are cached as .npz keyed by file, transcript and featuriser settings, so a re-run is a few "
        "seconds and editing one transcript invalidates exactly one cache entry. The structure is exactly "
        "what generation consumes, so there is no gap between training and inference behaviour."
    )

    h.h2("Stage 5 · Test the model before you train it")
    h.p(
        "Training is the expensive part, so the expensive part is not where you should discover that "
        "something is wrong. `check` loads the real weights and runs them, once, in about a minute:"
    )
    h.table(["Check", "What it proves"], [
        ["gpu", "CUDA is present, and whether this card needs fp16 rather than bf16"],
        ["chatterbox", "the wheel imports, and whether it needs the T3 weight swap"],
        ["weights", "ve.pt, s3gen.pt, the tokenizer and the base T3 are all on disk"],
        ["data", "the manifests parse and the first clip decodes as 16 kHz audio"],
        ["features", "one clip really becomes the five tensors T3 trains on"],
        ["generate", "the RAW model speaks one Sheng sentence -> preflight/baseline_raw.wav"],
        ["train-step", "three real optimizer steps: loss finite, gradients flow, weights change"],
    ], widths=[3.2, 13.0])
    h.code([
        "sheng-chatterbox check                 # full pre-flight (~1 min on a T4)",
        "sheng-chatterbox check --quick         # skip the audio parts (~10 s)",
        "sheng-chatterbox preflight --json      # same thing, machine-readable",
    ], caption="Terminal")
    h.p(
        "Two of these checks matter more than the rest. **generate** writes the raw model's rendering of "
        "a Sheng sentence to `artifacts/preflight/baseline_raw.wav`: that is the “before” of every A/B in "
        "chapter 6, so you hear the starting point while it is still the starting point. **train-step** runs "
        "three optimizer steps and asserts that the weights actually changed — the entire training path, "
        "minus the hour. If a parameter were silently frozen, or the loss were NaN, you would find out here "
        "and not at step 400."
    )
    h.callout(
        "Training now checks itself",
        "`sheng-chatterbox train` runs the pre-flight first and refuses to start a long run if it fails "
        "(`--skip-check` bypasses it, `all` runs it as its own stage). The verdict is also recorded in "
        "progress.md: a stage called `check` sits between `model` and `train`.",
    )

    h.h2("Stage 6 · Train")
    h.code([
        "sheng-chatterbox train --profile t4 --allow-small-gpu --dry-run",
        "sheng-chatterbox train --profile t4 --allow-small-gpu --steps 600 --max-hours 2.5",
    ], caption="Terminal: always dry-run first")

    h.h3("Progress: what you should see")
    h.p("Three layers of feedback, because a 50-minute silence is indistinguishable from a crash:")
    h.code([
        "# 1. before step 1 - the featurisation pass (otherwise the first epoch looks frozen)",
        "[train] featurising clips: 100%|##########################| 38/38 [01:12<00:00, 1.90s/clip]",
        "[train] featurised 38/38 clips in 71.9s",
        "",
        "# 2. the driver's own line, every 10 s (survives the trainer's output going to a log file)",
        "[train] ##############.......... 320/600  53% - loss 1.8234 - 4.21 s/step - eta 19m 39s",
        "",
        "# 3. the trainer's step bar, with loss and ETA",
        "[train] steps:  52%|#############.........| 312/600 [21:47<20:06, 4.19s/step, loss=1.8412]",
    ], caption="Three layers, same numbers")
    h.bullets([
        "The driver line is what you watch: it keeps reporting even when the trainer writes to "
        "`artifacts/logs/<run>/train.log` and only the file gets the details.",
        "`--progress on|off|auto` controls the trainer's own bar; `SHENG_NO_PROGRESS=1` silences every "
        "bar (log files, CI), `SHENG_PROGRESS=1` forces them on in a notebook that pipes its stdout.",
        "The featurisation bar is cached: a second run, or a resume after a disconnect, is instant there.",
    ])
    h.table(["Knob", "T4 value", "Why"], [list(row) for row in C.HYPERPARAMS], widths=[3.6, 5.4, 7.2])
    h.p(
        "The dry run featurises one batch and runs one forward/backward pass, printing tensor shapes and "
        "peak VRAM. If it passes, training will fit — that is the cheapest possible way to find out."
    )
    h.callout(
        "Disconnects are normal on free Colab",
        "Checkpoints are written every 100 steps as fp16 (about 1 GB each) with the last three kept, and "
        "`latest/` is refreshed after every save. Re-running `sheng-chatterbox train` resumes from there, "
        "and the learning-rate schedule continues from the saved step instead of restarting. "
        "`--max-hours` stops the loop cleanly before Colab kills the session, and the SIGINT handler "
        "writes a checkpoint before exiting.",
    )

    h.h2("Stage 7 · The Msingi-style playbook")
    h.numbers([
        "Swahili is the matrix, English is embedded. Not translation: code-switching is how people speak, "
        "and Sheng is the hardest useful version of that test.",
        "Train small, evaluate brutally. 21 minutes and 600 steps, judged by listening to held-out prompts "
        "against the raw model, not by a loss curve.",
        "Own the whole path: data → fine-tune → A/B → Hub → Modal. Reproducible and replaceable.",
    ])
    h.p(
        "MsingiAI's published models are trained at a much larger scale — hundreds of hours and bigger "
        "budgets. This recipe is deliberately the one-hour version: same principles, same evaluation "
        "discipline, a dataset a student can download and a GPU a student can borrow. If you later point "
        "the pipeline at a different backbone, only the featurisation and the model-loading call are "
        "architecture-specific; the data pipeline, the loop and the evaluation stay the same."
    )


def evaluation(h: Handbook) -> None:
    h.page_break()
    h.h1("Proof: raw versus fine-tuned", "06")
    h.lead(
        "The only question that matters is whether the fine-tune speaks Sheng on text it has never seen. "
        "Everything here exists to answer that honestly."
    )
    h.h2("The comparison is fair by construction")
    h.bullets([
        "The same five prompts for both models.",
        "The same reference clip and the same knobs (exaggeration 0.5, cfg 0.5, temperature 0.8).",
        "One variable: t3_mtl23ls_v2.safetensors (raw) versus t3_cfg.safetensors (fine-tuned).",
        "Every render logged with its duration and real-time factor (wall time ÷ audio time).",
    ])
    h.code([
        "sheng-chatterbox eval --ab --step latest",
        "sheng-chatterbox eval --ab --step 400      # compare an earlier checkpoint too",
    ], caption="Terminal")
    h.table(["Prompt", "Text", "What it probes"], [list(row) for row in C.EVAL_PROMPTS],
            widths=[3.0, 8.6, 4.6])

    h.h2("Listen like a reviewer")
    h.numbers([
        "With the transcript. Play it while reading. Could a Nairobi listener write it down?",
        "Without the transcript. Does it sound like the speaker, or like a generic Swahili voice?",
        "The unseen-vocab clip. If the fine-tune only wins on training sentences, it memorised rather than "
        "learned.",
        "The long clip. It must end, not loop. Drift is the first thing to break.",
    ])
    h.callout("On automatic metrics",
               "CER/WER from an ASR judge (Whisper, or msingiai/sauti-asr) is a useful sanity number: it "
               "catches mangled words and it scales. But no metric hears an accent — WER can be perfect "
               "while the voice still sounds foreign. Report both, and say which one decided your "
               "checkpoint.", color=C.AMBER, fill="FDF6E9")

    h.h2("The interactive version")
    h.p(
        "Every UI in this repository has a Compare tab: one sentence, both models, one click. That is the "
        "demo you show people, because the difference is audible within two seconds."
    )


def shipping(h: Handbook) -> None:
    h.page_break()
    h.h1("Ship it: Hugging Face, Modal and the UIs", "07")
    h.lead(
        "Export is mostly copying files, because only one file is genuinely new. Hosting is two free "
        "services and one paid-by-the-second GPU."
    )

    h.h2("Export")
    h.table(["File", "What it is", "Size"],
            [
                ["t3_cfg.safetensors", "the fine-tuned T3 in fp16 — the only new thing", "~1 GB"],
                ["ve.pt", "voice encoder, unchanged", "~25 MB"],
                ["s3gen.pt", "vocoder, unchanged", "~700 MB"],
                ["grapheme tokenizer json", "text tokenizer, unchanged", "~1 MB"],
                ["samples/", "the A/B renders, shipped alongside the weights", "small"],
                ["README.md + load snippet", "so the next person needs no explanation", "small"],
            ], widths=[5.4, 7.6, 3.2])
    h.code([
        "sheng-chatterbox export --step latest",
        "",
        "from chatterbox.mtl_tts import ChatterboxMultilingualTTS as TTS",
        "m = TTS.from_local(dir, \"cuda\", t3_model=\"t3_cfg.safetensors\")   # newer wheels",
        "# 0.1.7 from PyPI has no t3_model= -> load the base model, then swap the weights:",
        "m = TTS.from_local(dir, \"cuda\")",
        "m.t3.load_state_dict(load_file(dir + \"/t3_cfg.safetensors\"), strict=True)",
        "m.prepare_conditionals(\"voice.wav\", exaggeration=0.5)",
        "wav = m.generate(text, language_id=\"sw\", cfg_weight=0.5, temperature=0.8)",
    ], caption="Export, then load it anywhere (both wheel generations)")
    h.callout(
        "The version trap, and why the loader exists",
        "from_local() gained a t3_model= argument partway through Chatterbox's life. PyPI's 0.1.7 "
        "does not have it and always loads t3_mtl23ls_v2.safetensors, so calling it with t3_model= "
        "raises TypeError. sheng_chatterbox/loader.py inspects the installed signature, passes the "
        "argument when it exists, and otherwise loads the base model and copies the fine-tuned T3 "
        "weights in afterwards - fixing a wrapped state dict and a mismatched vocabulary size on the way.",
        color=C.AMBER, fill="FDF6E9",
    )

    h.h2("Hugging Face: the model repo")
    h.code([
        "pip install -U huggingface_hub",
        "hf auth login                      # a WRITE token",
        "",
        "from huggingface_hub import HfApi",
        "api, repo = HfApi(), \"your-user/chatterbox-sheng\"",
        "api.create_repo(repo, repo_type=\"model\", exist_ok=True)",
        "api.upload_folder(folder_path=export_dir, repo_id=repo, repo_type=\"model\")",
        "# also upload the raw t3_mtl23ls_v2.safetensors so the hosted copy can A/B",
    ], caption="Terminal / Python")
    h.p(
        "The model card is the documentation most people will actually read. State what it is, what it was "
        "trained on, how to load it, the exact knobs it was trained with, and its limits. The notebook "
        "writes one for you."
    )

    h.h2("Hugging Face: the Gradio Space")
    h.code([
        "cd deploy/hf_space",
        "cp -r ../../app ./app          # the Space imports the same UI package",
        "hf repo create sheng-tts --repo-type space --space-sdk gradio",
        "hf upload sheng-tts . . --repo-type space",
        "# variables: SHENG_HF_REPO=your-user/chatterbox-sheng, SHENG_DEVICE=cuda|cpu",
    ], caption="Terminal")
    h.p(
        "A free CPU Space renders a short sentence in roughly 20–60 seconds — fine for a demo link, "
        "painful for real use. That gap is exactly what the next section closes."
    )

    h.h2("Modal: a real GPU that scales to zero")
    h.code([
        "pip install modal",
        "modal setup",
        "modal run deploy/modal_app.py::prepare     # base model + your HF T3 into a Volume",
        "modal serve deploy/modal_app.py            # dev URL with hot reload",
        "modal deploy deploy/modal_app.py           # permanent URL",
    ], caption="From your laptop, not from Colab")
    h.table(["Route", "Type", "What it returns"], [list(row) for row in C.SHIP_ROUTES],
            widths=[3.3, 3.3, 9.6])
    h.code([
        "URL=https://<workspace>--sheng-tts-web.modal.run",
        "curl -sS \"$URL/health\"",
        "curl -sS \"$URL/generate\" -H 'Content-Type: application/json' \\",
        "     -d '{\"text\":\"Sasa wewe, unajua vile mambo iko.\",\"variant\":\"ft\"}' -o sheng.wav",
        "curl -sS \"$URL/compare\" -H 'Content-Type: application/json' \\",
        "     -d '{\"text\":\"Honestly speaking, hiyo meeting ilikuwa too long.\"}'",
    ], caption="Smoke test")
    h.p(
        "The app keeps weights in a Modal Volume, so a cold start is a disk read rather than a 3 GB "
        "download. One T4 container, min_containers=0, a five-minute warm tail: you pay per second, and "
        "nothing while idle. If your weights repo is private, create a Modal secret named “huggingface” "
        "containing HF_TOKEN — the app already looks for it."
    )

    h.h2("The three UIs, one implementation")
    h.table(["Where", "How", "Good for"],
            [
                ["Colab", "python -m app.ui --share in the last cell", "testing right after training; temporary link"],
                ["Hugging Face Space", "deploy/hf_space/", "a permanent link, free, slow on CPU"],
                ["Modal", "deploy/modal_app.py → /ui", "a fast GPU demo plus the HTTP API"],
                ["Local", "python -m app.ui --model-dir ./model", "working offline"],
            ], widths=[3.6, 6.4, 6.2])
    h.bullets([
        "Speak — text, voice, reference clip and the three knobs.",
        "Compare — one sentence from both models at once. This is the proof.",
        "How this model was made — the frozen/trained table, so nobody has to ask.",
    ])


def closing(h: Handbook) -> None:
    h.page_break()
    h.h1("Other Kenyan languages, limits and ethics", "08")
    h.h2("The same pipeline, other languages")
    h.table(["Language", "Script", "language_id", "Notes"], [list(row) for row in C.LANGUAGES],
            widths=[4.6, 3.0, 2.6, 6.2])
    h.p(
        "For Latin-script Kenyan languages, start with language_id=\"sw\": it is the closest supported "
        "language, the tokenizer reads the characters correctly, and the fine-tune moves the acoustics "
        "toward your speaker. Amharic and Tigrinya need a tokenizer extension, which is a genuine research "
        "problem rather than a configuration change."
    )

    h.h2("Honest limits of a 21-minute fine-tune")
    h.bullets([
        "One speaker, one register. Other voices come from prepare_conditionals() and work best on voices "
        "close to the data.",
        "Long text drifts. Split into sentences; the UIs already keep prompts short.",
        "English-only text is acceptable, not good: the model was tuned for Sheng.",
        "Numbers, acronyms and names are grapheme-level guesses. Write “em pesa” instead of “M-Pesa” when "
        "pronunciation matters.",
    ])

    h.h2("Ethics, and the boring legal parts")
    h.bullets([
        "Written permission for every cloned voice. A public figure is a likeness right, not a dataset.",
        "Chatterbox output carries a Perth imperceptible watermark. Do not remove it.",
        "Say “synthetic” somewhere in the product. It is cheap and it is honest.",
        "Dataset licences travel with the data; check the terms before commercial use.",
    ])

    h.h2("Monday morning, in order")
    h.numbers([f"{head} — {body}" for head, body in C.ROADMAP])

    h.page_break()
    h.h1("Glossary")
    h.table(["Term", "Plain meaning"],
            [
                ["Checkpoint", "a saved copy of the model's weights at a step; what you resume from and ship"],
                ["Codec / speech token", "a compression of audio into discrete units; ~25 per second here"],
                ["CFG (classifier-free guidance)", "blending conditioned and unconditioned predictions to push "
                                                    "the model toward the prompt"],
                ["Embedding", "a learned vector for a token (or a speaker, or a position)"],
                ["Epoch / step", "one pass over the data / one optimizer update; we count steps"],
                ["Featurisation", "turning raw data into the exact tensors the model consumes"],
                ["Fine-tuning", "continuing training from pretrained weights on your small dataset"],
                ["Frozen", "weights with requires_grad=False: they do not change during training"],
                ["fp16 / bf16", "16-bit floating point. bf16 is safer but Turing GPUs (T4) lack it"],
                ["Gradient descent", "updating weights in the direction that lowers the loss"],
                ["LoRA", "fine-tuning via small added matrices instead of all the weights"],
                ["Loss", "one number measuring how wrong the model is; the thing training minimises"],
                ["Overfitting", "memorising the training data so new inputs stop working"],
                ["RTF (real-time factor)", "seconds of compute per second of audio; below 1 is faster than real time"],
                ["Sampling", "choosing the next token from a probability distribution"],
                ["Sheng", "Swahili/English code-switched urban Kenyan speech"],
                ["Speaker embedding", "a 256-number fingerprint of a voice, from a reference clip"],
                ["T3", "Chatterbox's 0.5 B Llama that maps text tokens to speech tokens"],
                ["Transformer", "the attention-based architecture behind T3, GPT, Llama and friends"],
                ["Vocoder (s3gen)", "the component that turns speech tokens back into a waveform"],
            ], widths=[4.6, 11.6], size=8.6)

    h.h2("Credits and licence")
    h.p("Model: Resemble AI Chatterbox (MIT). Dataset: lyle-mlengineer/kenyan-celebs. Fine-tuning approach "
        "inspired by stlohrey/chatterbox-finetuning and the CoRal fork's preprocess/train/eval split. "
        "Regional standard this recipe aims at: MsingiAI Sauti, Nairobi.")
    h.p("Code in this repository is MIT licensed. The weights you produce are your responsibility — see the "
        "ethics section above.", italic=True, color=C.SLATE)


def main() -> None:
    h = Handbook()
    front_matter(h)
    foundations(h)
    speech(h)
    transformers(h)
    finetuning(h)
    recipe(h)
    evaluation(h)
    shipping(h)
    closing(h)
    h.header_footer(C.TITLE)
    h.save(str(OUT))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
