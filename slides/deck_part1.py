"""Slides 1–24: cover, foundations, speech & TTS, transformers.

Split from `deck_slides.py` only to keep each module readable; `deck_slides.build()`
calls both halves on the same `Deck`.
"""

from __future__ import annotations

import math

from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

import content as C
from build_deck import CW, H, M, W, connector, rect, text


def build_part1(d) -> None:
    # ---------------------------------------------------------------- cover
    d.cover()

    # ---------------------------------------------------------- what & facts
    s = d.new()
    d.chrome(s, "What we are making", "A TTS model that speaks Sheng, not “Swahili with an accent”")
    from build_deck import bullets

    bullets(s, M, 1.95, 6.1, 3.5, [
        "The problem: open TTS models read Swahili, but they read it like a foreigner — and they "
        "stumble exactly where Nairobi speech lives, on English words inside Swahili sentences.",
        "The fix: take an MIT-licensed model that already knows Swahili, and teach it one voice and "
        "one register with 21 minutes of real Sheng.",
        "The constraint: it has to run on a free Colab T4, or it is not a recipe a student can follow.",
        "The proof: the raw model and the fine-tune, side by side, same sentence, same knobs.",
    ], size=14.5, gap=11)
    panel_x, panel_w = M + 6.35, CW - 6.35
    rect(s, panel_x, 1.95, panel_w, 3.28, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, panel_x + 0.32, 2.18, panel_w - 0.64, 0.3, "THE SAME SENTENCE, TWO MODELS", size=10,
         color=C.SLATE, bold=True, spacing=1.2)
    text(s, panel_x + 0.32, 2.6, panel_w - 0.64, 1.0,
         "“Sasa wewe, unajua vile mambo iko.\nLet me tell you, hii ni serious.”",
         size=17, color=C.INK, italic=True, line_spacing=1.25)
    rect(s, panel_x + 0.32, 3.76, panel_w - 0.64, 0.012, fill=C.LINE)
    text(s, panel_x + 0.32, 3.92, panel_w - 0.64, 0.4, "raw Chatterbox", size=12.5, color=C.RED, bold=True)
    text(s, panel_x + 0.32, 4.24, panel_w - 0.64, 0.4, "fine-tuned · 21 min of abel speaking Sheng",
         size=12.5, color=C.GREEN_DARK, bold=True)
    d.facts_strip(s)

    # ---------------------------------------------------------------- agenda
    s = d.new()
    d.chrome(s, "Agenda", "Eight sections, one hour, zero assumed background")
    col_w, row_h = CW / 2 - 0.18, 1.16
    for i, (num, title, sub) in enumerate(C.SECTIONS):
        col, row = i % 2, i // 2
        x = M + col * (col_w + 0.36)
        y = 1.95 + row * row_h
        text(s, x, y, 0.55, 0.4, num, size=15, color=C.GREEN, bold=True)
        text(s, x + 0.58, y - 0.03, col_w - 0.6, 0.36, title, size=16, color=C.INK, bold=True)
        text(s, x + 0.58, y + 0.32, col_w - 0.6, 0.5, sub, size=11.5, color=C.SLATE, line_spacing=1.1)

    # ======================================================== 01 FOUNDATIONS
    d.section("01", "Foundations", "What AI, machine learning and a “training loop” actually are — in the "
                                   "time it takes to drink a cup of tea.")

    s = d.new()
    d.chrome(s, "01 · Foundations", "Three words people use interchangeably, and never should")
    rings = [(C.BLUE, 3.5), (C.GREEN, 2.55), (C.INK, 1.6)]
    cx, cy = 3.05, 4.25
    for color, size in rings:
        rect(s, cx - size / 2, cy - size / 2, size, size, fill=None, line=color, line_w=1.6,
             shape=MSO_SHAPE.OVAL)
    text(s, cx - 1.62, 2.63, 3.24, 0.34, "Artificial Intelligence", size=12, color=C.BLUE, bold=True,
         align=PP_ALIGN.CENTER)
    text(s, cx - 1.12, 3.05, 2.24, 0.32, "Machine Learning", size=11, color=C.GREEN_DARK, bold=True,
         align=PP_ALIGN.CENTER)
    text(s, cx - 0.62, 3.95, 1.24, 0.32, "Deep Learning", size=10.5, color=C.INK, bold=True,
         align=PP_ALIGN.CENTER)
    bullets(s, 6.35, 1.95, CW - 5.6, 4.0, [
        "AI: the goal. Anything from a chess engine to a spam filter.",
        "ML: the method. You show 10,000 examples; it finds the pattern. No example, no model.",
        "DL: the machinery. Neural networks with millions to billions of numbers, trained by gradient descent.",
        "Where TTS lives: deep learning, at the intersection of language models and audio codecs.",
    ], size=14.5, gap=12)

    s = d.new()
    d.chrome(s, "01 · Foundations", "The training loop is four steps, repeated forever")
    steps = [("Data", "examples:\n(audio, transcript)"), ("Model", "a guess from\nthe current weights"),
             ("Loss", "one number:\nhow wrong?"), ("Update", "nudge every weight\ndownhill")]
    bw, gap = 2.35, 0.62
    for i, (label, sub) in enumerate(steps):
        x = M + i * (bw + gap)
        rect(s, x, 2.25, bw, 1.5, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
        text(s, x + 0.2, 2.45, bw - 0.4, 0.35, label, size=16, color=C.INK, bold=True, align=PP_ALIGN.CENTER)
        text(s, x + 0.2, 2.85, bw - 0.4, 0.7, sub, size=11.5, color=C.SLATE, align=PP_ALIGN.CENTER,
             line_spacing=1.15)
        if i < 3:
            connector(s, x + bw + 0.08, 3.0, x + bw + gap - 0.08, 3.0, color=C.GREEN, width=1.6)
    # the loop closes below the row: Update -> back to Data
    cx_update = M + 3 * (bw + gap) + bw / 2
    cx_data = M + bw / 2
    connector(s, cx_update, 3.75, cx_update, 4.24, color=C.GREEN, width=1.3, arrow=False)
    connector(s, cx_update, 4.24, cx_data + 0.02, 4.24, color=C.GREEN, width=1.3, arrow=False)
    connector(s, cx_data, 4.24, cx_data, 3.79, color=C.GREEN, width=1.3)
    text(s, cx_data + 0.6, 4.32, 3.4, 0.3, "gradient descent · repeat", size=11, color=C.GREEN_DARK,
         bold=True)
    text(s, M, 4.78, 5.3, 1.4,
         "The loop never “understands”. It reduces a number — and speech is a very forgiving target "
         "for that trick.", size=12, color=C.SLATE, italic=True, line_spacing=1.3)
    bullets(s, 6.35, 4.75, CW - 6.35, 2.1, [
        "Loss is the whole game: it defines what “good” means. Bad loss, bad model, no exceptions.",
        "One pass over the data = an epoch. Our dataset is so small that we count steps instead.",
        "Pre-training is this loop at massive scale, done by someone else. Fine-tuning is the same loop "
        "on your data.",
    ], size=12.5, gap=9)

    s = d.new()
    d.chrome(s, "01 · Foundations", "Three ways to learn, and why the middle one gave us ChatGPT")
    cards = [
        ("Supervised", "Every example comes with the answer.", "translation · ASR · our fine-tune", C.GREEN),
        ("Self-supervised", "The answer is hidden inside the data: predict the next token.",
         "GPT · Llama · T3 · Whisper", C.BLUE),
        ("Reinforcement", "No answer, just a reward. Trial, error, repeat.",
         "game agents · RLHF alignment", C.AMBER),
    ]
    cw = (CW - 2 * 0.4) / 3
    for i, (name, what, examples, color) in enumerate(cards):
        x = M + i * (cw + 0.4)
        rect(s, x, 1.95, cw, 2.65, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.045)
        rect(s, x, 1.95, 0.07, 2.65, fill=color)
        text(s, x + 0.3, 2.15, cw - 0.6, 0.35, name, size=15.5, color=C.INK, bold=True)
        text(s, x + 0.3, 2.58, cw - 0.6, 1.1, what, size=12.5, color=C.SLATE, line_spacing=1.25)
        text(s, x + 0.3, 3.95, cw - 0.6, 0.5, examples, size=10.5, color=color, bold=True)
    text(s, M, 4.95, CW, 1.6,
         "Chatterbox's T3 was trained self-supervised on 0.5 M hours of speech: given text, predict the "
         "next speech token. Our fine-tune is “keep doing that, on 21 minutes of Sheng, with the labels we "
         "have”. You are not teaching it language — you are redirecting it.",
         size=13.5, color=C.INK, line_spacing=1.35)

    s = d.new()
    d.chrome(s, "01 · Foundations", "Why this matters in Nairobi and not only in Palo Alto")
    bullets(s, M, 1.95, 6.6, 4.2, [
        "Data is the model: train mostly on English audio and it has never heard M-Pesa, matatu, or the "
        "rhythm of a sentence that starts in Swahili and ends in English.",
        "Low-resource is not low-value: hundreds of millions of Swahili speakers, very few MIT-licensed, "
        "tunable, locally-owned speech models — until recently.",
        "The blocks changed: you no longer need 10,000 hours. A frozen vocoder plus a 0.5 B language model "
        "plus one speaker is enough to be useful.",
        "That is the MsingiAI thesis, and the thesis of this deck: build small, evaluate brutally, own the "
        "whole path.",
    ], size=14, gap=13)
    rect(s, M + 6.95, 1.95, CW - 6.95, 3.9, fill=C.INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, M + 7.25, 2.2, CW - 7.55, 0.3, "THE GAP, IN ONE LINE", size=10, color=C.GREEN, bold=True,
         spacing=1.2)
    text(s, M + 7.25, 2.62, CW - 7.55, 2.6,
         "“Habari ya leo, jina langu ni…”\n\nA 153 M Swahili model wrote that in 2025 — trained from "
         "scratch, on purpose, because nothing else would.",
         size=14, color="D7DEE8", line_spacing=1.4)
    text(s, M + 7.25, 5.15, CW - 7.55, 0.4, "Msingi1 · MsingiAI, Nairobi", size=11, color=C.GREEN, bold=True)

    # ============================================================= 02 SPEECH
    d.section("02", "Speech & TTS", "How a sound becomes numbers, how text becomes sound, and the six "
                                    "families of text-to-speech.")

    s = d.new()
    d.chrome(s, "02 · Speech", "Sound is a wave; a model needs a list of numbers")
    bx, by, bw2 = M, 1.98, 5.6
    rect(s, bx, by, bw2, 1.65, fill=C.MIST)
    pts = []
    for i in range(120):
        t = i / 119
        amp = 0.36 * (0.4 + 0.6 * abs(math.sin(t * 3.1))) * math.sin(i * 1.35)
        pts.append((bx + 0.05 + t * (bw2 - 0.1), by + 0.82 + amp))
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        connector(s, x1, y1, x2, y2, color=C.GREEN_DARK, width=1.0, arrow=False)
    text(s, bx + 0.18, by + 1.28, bw2 - 0.36, 0.3, "waveform · amplitude over time", size=9.5, color=C.SLATE)
    bullets(s, bx, by + 1.95, bw2, 2.6, [
        "Sample rate: 16,000 numbers per second is what speech models usually eat; 24 kHz is what they "
        "often produce.",
        "Frames: audio is read in ~20 ms slices — that is where “25 speech tokens per second” comes from.",
        "Mel spectrogram: a picture of which frequencies are loud, the classic step between waveform and "
        "vocoder.",
    ], size=13, gap=9)
    bullets(s, M + 6.35, 1.98, CW - 6.35, 4.3, [
        "Why not predict raw samples? 16,000 numbers a second is a hopeless sequence for an autoregressive "
        "model.",
        "Why tokens? A codec compresses audio into ~25 units/second, so TTS becomes a language-modelling "
        "problem — 640× shorter.",
        "Why a 6-second reference? Long enough to fingerprint a voice (256 numbers), short enough to "
        "condition on every request.",
    ], size=13, gap=11)

    s = d.new()
    d.chrome(s, "02 · Speech", "The pipeline every modern TTS shares")
    blocks = [("Text", "graphemes", 1.55, C.SLATE), ("Tokenizer", "ids", 1.9, C.BLUE),
              ("Language model", "text → speech tokens", 2.9, C.GREEN),
              ("Vocoder", "tokens → audio", 2.4, C.SLATE)]
    x = M
    for i, (label, sub, width, color) in enumerate(blocks):
        rect(s, x, 2.5, width, 1.05, fill=C.MIST, line=color, line_w=1.2,
             shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.09)
        text(s, x + 0.12, 2.66, width - 0.24, 0.3, label, size=13, color=C.INK, bold=True,
             align=PP_ALIGN.CENTER)
        text(s, x + 0.12, 2.98, width - 0.24, 0.34, sub, size=10, color=C.SLATE, align=PP_ALIGN.CENTER)
        if i < 3:
            connector(s, x + width + 0.05, 3.02, x + width + 0.42, 3.02, color=C.INK, width=1.3)
        x += width + 0.47
    rect(s, M + 1.2, 4.15, 4.1, 0.85, fill=C.INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.09)
    text(s, M + 1.35, 4.3, 3.8, 0.3, "Voice encoder", size=12.5, color="FFFFFF", bold=True,
         align=PP_ALIGN.CENTER)
    text(s, M + 1.35, 4.6, 3.8, 0.3, "reference clip → speaker vector", size=9.5, color="9BA8BA",
         align=PP_ALIGN.CENTER)
    connector(s, M + 3.15, 4.15, M + 3.15, 3.62, color=C.INK, width=1.3)
    connector(s, M + 5.35, 4.55, M + 5.95, 3.62, color=C.INK, width=1.3, dash=True)
    text(s, M, 5.2, CW, 1.3,
         "Two models, one system. The language model decides what is said; the vocoder decides what it "
         "sounds like. Chatterbox splits it further: T3 (text → tokens), s3gen (tokens → audio), and a "
         "separate voice encoder that only answers “who”.",
         size=13.5, color=C.INK, line_spacing=1.35)

    s = d.new()
    d.chrome(s, "02 · Speech", "Six families of text-to-speech — and where Chatterbox sits")
    d.table(s, M, 1.83, [2.55, 3.35, 2.35, 3.64],
            [["Family", "How it works", "Good at", "Weak at"], *C.TTS_VARIANTS], size=12.5)
    text(s, M, 6.32, CW, 0.5,
         "Chatterbox = an LLM over audio tokens + a flow-matching vocoder — so its language half trains "
         "exactly like a text model.", size=12.5, color=C.SLATE, line_spacing=1.25)

    s = d.new()
    d.chrome(s, "02 · Speech", "Inside Chatterbox: four parts, exactly one of them yours")
    d.table(s, M, 1.83, [2.95, 2.55, 4.35, 2.04],
            [["Component", "File", "Job", "Trained?"], *C.ANATOMY], size=13,
            colors=[C.INK, C.SLATE, C.SLATE, C.GREEN], row_h=0.95)
    bullets(s, M, 5.3, CW, 1.6, [
        "Freezing the vocoder is a guarantee, not a trick: no fine-tune can degrade the audio, because the "
        "part that makes audio is bit-for-bit the original.",
        "The voice still comes from a reference clip at inference — the fine-tune teaches language and "
        "delivery, not “a new person”.",
    ], size=13, gap=8)

    # ========================================================= 03 TRANSFORMERS
    d.section("03", "LLMs & transformers", "Tokenization, embeddings, attention, sampling: four ideas that "
                                           "explain every modern language model.")

    s = d.new()
    d.chrome(s, "03 · Transformers", "Tokenization: text is not the model's language, tokens are")
    rect(s, M, 1.95, CW, 1.0, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(s, M + 0.3, 2.12, 3.0, 0.3, "TEXT", size=10, color=C.SLATE, bold=True, spacing=1.2)
    text(s, M + 0.3, 2.44, CW - 0.6, 0.4, "“Sasa wewe, unajua vile mambo iko.”", size=19, color=C.INK)
    rect(s, M, 3.12, CW, 1.0, fill=C.INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(s, M + 0.3, 3.29, 3.0, 0.3, "TOKENS → IDS", size=10, color=C.GREEN, bold=True, spacing=1.2)
    text(s, M + 0.3, 3.6, CW - 0.6, 0.4, "[START] 412 1188 7 9902 33 551 … [STOP]",
         size=16, color="D7DEE8", font="Consolas")
    bullets(s, M, 4.45, CW * 0.55, 2.4, [
        "Sub-word: common words become one token, rare words split. Finite vocabulary, infinite text.",
        "Grapheme: roughly one token per character unit — what Chatterbox's multilingual text tokenizer "
        "uses, so any Latin-script word is possible.",
        "Special tokens mark structure: [START] text [STOP] here, and the same for speech.",
    ], size=12.5, gap=9)
    bullets(s, M + 6.35, 4.45, CW - 6.35, 2.4, [
        "Speech side: S3 tokens, ~25 per second of audio.",
        "One training example is literally [START] text [STOP] → [START] speech [STOP].",
        "Vocabulary mismatch is the classic fine-tuning bug: pad or trim the embedding matrix to the base "
        "model's size before loading.",
    ], size=12.5, gap=9)

    s = d.new()
    d.chrome(s, "03 · Transformers", "Embeddings: meaning as a direction in space")
    words = [("sasa", [0.31, -0.62, 0.08, 0.44]), ("habari", [0.28, -0.55, 0.12, 0.39]),
             ("meeting", [-0.41, 0.22, 0.63, -0.05])]
    for i, (word, vec) in enumerate(words):
        y = 2.0 + i * 0.92
        text(s, M, y + 0.12, 1.35, 0.35, word, size=13, color=C.INK, bold=True)
        for j, v in enumerate(vec):
            color = C.GREEN if v > 0 else C.RED
            rect(s, M + 1.45 + j * 0.92, y, 0.78, 0.58, fill=C.MIST, line=C.LINE,
                 shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
            text(s, M + 1.45 + j * 0.92, y + 0.14, 0.78, 0.3, f"{v:+.2f}", size=11, color=color,
                 align=PP_ALIGN.CENTER, bold=True)
    text(s, M + 1.45, 4.85, 4.8, 0.4, "…in reality 1024–4096 numbers per token", size=10.5,
         color=C.SLATE, italic=True)
    bullets(s, M + 6.35, 1.95, CW - 6.35, 4.6, [
        "Learned, not hand-made: the table trains with everything else, so “similar use” becomes “similar "
        "vector”.",
        "Position matters: without it, attention sees a bag of words. Chatterbox uses rotary embeddings "
        "(RoPE).",
        "Conditioning is embedding-shaped too: the 256-number speaker vector and the exaggeration scalar "
        "are injected into T3.",
        "This is the layer you resize when a vocabulary changes — and the reason the padding trick exists.",
    ], size=13, gap=11)

    s = d.new()
    d.chrome(s, "03 · Transformers", "Attention: every token asks “what matters to me?”")
    toks = ["[START]", "sasa", "wewe", "unajua", "vile", "mambo", "iko", "."]
    tw = 1.36
    text(s, M, 1.95, CW, 0.4, "“unajua” attends to everything before it — never to the future",
         size=12, color=C.SLATE)
    for i, t in enumerate(toks):
        x = M + 0.25 + i * tw
        rect(s, x, 3.15, tw - 0.14, 0.5, fill=C.MIST, line=C.LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
             radius=0.14)
        text(s, x, 3.26, tw - 0.14, 0.3, t, size=10.5, color=C.INK, align=PP_ALIGN.CENTER)
    for src in (3, 5):
        for dst in range(src):
            connector(s, M + 0.25 + src * tw + (tw - 0.14) / 2, 3.15,
                      M + 0.25 + dst * tw + (tw - 0.14) / 2, 2.62, color=C.GREEN, width=0.75, arrow=False)
    bullets(s, M, 3.95, CW * 0.47, 2.6, [
        "Q, K, V: each token emits a query, a key and a value. The score is how well my query matches your "
        "key.",
        "Causal mask: the future is set to −∞ before softmax, so generation can only look left — that is "
        "what makes next-token prediction possible.",
        "Multi-head: 16–32 of these in parallel, each free to track something different.",
    ], size=12.5, gap=8)
    bullets(s, M + CW * 0.53, 3.95, CW * 0.47, 2.6, [
        "Self-attention: within the text, and within the speech tokens.",
        "Cross-attention: the vocoder looks at the tokens while it synthesises audio.",
        "It is quadratic in length — why long text drifts, and why we cap at 512 text / 1024 speech tokens.",
    ], size=12.5, gap=8)

    s = d.new()
    d.chrome(s, "03 · Transformers", "The block that gets stacked 24–30 times")
    y = 1.95
    for label, color in [("Multi-head attention", C.GREEN), ("Add & norm", C.SLATE),
                         ("Feed-forward MLP", C.BLUE), ("Add & norm", C.SLATE)]:
        rect(s, M + 1.2, y, 4.4, 0.7, fill=C.MIST, line=color, line_w=1.2,
             shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.09)
        text(s, M + 1.42, y + 0.19, 4.0, 0.35, label, size=13, color=C.INK, bold=True)
        y += 0.9
    rect(s, M + 0.45, 1.95, 0.05, 3.42, fill=C.LINE)
    text(s, M + 0.05, 3.45, 1.1, 0.4, "× N", size=12.5, color=C.GREEN, bold=True, align=PP_ALIGN.CENTER)
    text(s, M, 5.5, 6.0, 0.9,
         "Residual connections let gradients reach the bottom; layer norm keeps the numbers sane. Nothing "
         "exotic — just repeat until it thinks.", size=12.5, color=C.SLATE, line_spacing=1.3)
    rows = [[label, desc.split(",")[0]] for label, _example, desc in C.TRANSFORMER_STEPS]
    d.table(s, M + 6.35, 1.9, [1.9, 3.64], [["Step", "What happens"], *rows], size=11.5, row_h=0.66)

    s = d.new()
    d.chrome(s, "03 · Transformers", "Sampling: the model gives you probabilities, you pick")
    d.table(s, M, 1.83, [2.6, 4.4, 4.89], [
        ["Knob", "What it does", "TTS intuition"],
        ("temperature", "divides the logits before softmax; ↓ greedy, ↑ wild",
         "0.8 default; above ~1.1 it starts babbling"),
        ("top-k / top-p", "throw away the improbable tail, then sample",
         "kills rare-token pops and clicks"),
        ("repetition penalty", "punish tokens already used",
         "stops the loop that long text invites"),
        ("cfg_weight", "blend conditioned vs unconditioned prediction",
         "how hard to follow the text and the reference voice"),
        ("exaggeration", "Chatterbox's emotion scalar, injected as a vector",
         "0.5 = neutral, the trained value; higher = drama, less stability"),
    ], size=12.5, row_h=0.74, colors=[C.INK, C.SLATE, C.GREEN_DARK])
    text(s, M, 5.95, CW, 0.9,
         "Fixed knobs are a review protocol, not a preference: comparing raw vs fine-tuned means everything "
         "except the weights stays identical — otherwise you are comparing settings.",
         size=13, color=C.INK, line_spacing=1.3)

    s = d.new()
    d.chrome(s, "03 · Transformers", "Why an LLM inside a TTS model is not a gimmick")
    bullets(s, M, 1.95, CW * 0.5, 4.2, [
        "Speech is a sequence problem: 25 tokens/second, predictable, with long-range structure — prosody, "
        "a rising question, the pause before a punchline.",
        "The architecture that models words also models speech tokens, and it already knows the language, "
        "so TTS inherits that knowledge.",
        "Fine-tuning a language model is a mature craft: warmup, cosine schedules, gradient clipping, "
        "fp16. You get all of it free.",
    ], size=13.5, gap=12)
    rect(s, M + 6.35, 1.95, CW - 6.35, 4.2, fill=C.MIST, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(s, M + 6.65, 2.2, CW - 6.95, 0.3, "THE ONE-LINE VERSION", size=10, color=C.SLATE, bold=True,
         spacing=1.2)
    text(s, M + 6.65, 2.62, CW - 6.95, 3.2,
         "TTS stopped being signal processing and became language modelling with a decoder bolted on.\n\n"
         "Fine-tuning one therefore looks like fine-tuning a chatbot — which is why this deck can exist.",
         size=15, color=C.INK, line_spacing=1.5)
