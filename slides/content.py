"""Shared content for the deck (PPTX) and the handbook (DOCX).

One source of truth for the facts, the tables and the numbers, so the slides and the
document can never disagree with each other or with the README.
"""

from __future__ import annotations

# --------------------------------------------------------------------- palette
INK = "0E1520"          # near-black navy: covers, section dividers
INK_SOFT = "1B2534"     # panels on dark
PAPER = "FFFFFF"        # content slides
MIST = "F2F5F8"         # light panel fill
LINE = "DCE3EA"         # hairlines / table rules
SLATE = "5A6675"        # secondary text
GREEN = "00A86B"        # Kenyan green: accent, "fine-tuned"
GREEN_DARK = "07724A"
AMBER = "E8A33D"        # highlight
RED = "D64545"          # "raw model" / warnings
BLUE = "2D6CDF"         # tertiary accent (diagrams)

FONT = "Calibri"
FONT_DISPLAY = "Calibri"

# ----------------------------------------------------------------- title block
TITLE = "Teaching Chatterbox to speak Sheng"
SUBTITLE = "Fine-tuning an open TTS model for Swahili + English code-switching on one free T4"
KICKER = "AI · speech · transformers · fine-tuning · deployment"
BYLINE = "A beginner-friendly walkthrough, a complete recipe, and the code to ship it"

# --------------------------------------------------------------------- facts
FACTS: list[tuple[str, str]] = [
    ("0.5 B", "parameters trained (T3)"),
    ("21 min", "of Sheng audio"),
    ("600", "optimizer steps"),
    ("~50 min", "on a free Colab T4"),
    ("16 kHz", "audio in · 24 kHz out"),
    ("~1 GB", "checkpoint you ship"),
]

# --------------------------------------------------------------- the pipeline
PIPELINE: list[tuple[str, str]] = [
    ("Dataset", "lyle-mlengineer/kenyan-celebs · 42 clips · one speaker"),
    ("Prep", "16 kHz mono WAVs · verbatim transcripts · train/val split"),
    ("Featurise", "text tokens · S3 speech tokens · speaker emb · 6 s prompt"),
    ("Train", "T3 only · fp16 · AdamW 5e-5 · cosine · 600 steps"),
    ("Evaluate", "5 fixed prompts · raw vs fine-tuned · listen twice"),
    ("Ship", "export dir → Hugging Face → Modal (+ Gradio UI)"),
]

# ------------------------------------------------------------ model anatomy
ANATOMY: list[tuple[str, str, str, str]] = [
    ("Voice encoder", "ve.pt", "6 s reference clip → 256-d speaker vector", "frozen"),
    ("T3 language model", "t3_cfg.safetensors", "text tokens → speech tokens, 0.5 B Llama", "TRAINED"),
    ("S3 tokenizer", "inside s3gen", "audio → tokens at 25 per second", "frozen"),
    ("s3gen vocoder", "s3gen.pt", "speech tokens → 24 kHz waveform", "frozen"),
]

# ------------------------------------------------------------ tts variants
TTS_VARIANTS: list[tuple[str, str, str, str]] = [
    ("Concatenative", "splice recorded units", "perfectly clear", "robotic; needs studio hours"),
    ("Parametric (HMM/DNN)", "predict features, vocoder sings", "tiny, fast", "buzzy, flat"),
    ("Seq2seq spectrogram", "text → mel → vocoder", "natural", "one voice per model"),
    ("Flow matching / diffusion", "iteratively denoise to audio", "very natural, zero-shot", "slower; needs a GPU"),
    ("Autoregressive tokens", "LLM over audio-codec tokens", "expressive, clones from seconds", "can drift on long text"),
    ("Streaming / real-time", "chunked token LM", "sub-200 ms agents", "less expressive"),
]

# --------------------------------------------------------------- hyperparams
HYPERPARAMS: list[tuple[str, str, str]] = [
    ("Trainable parameters", "≈0.5 B (T3 only)", "ve + s3gen frozen"),
    ("Precision", "fp16 + grad scaler", "Turing has no native bf16"),
    ("Batch", "2 × grad-accum 4 = 8", "same effective batch on T4/L4/A100"),
    ("Optimiser", "AdamW β=(0.9, 0.95), wd 0.01", "the LLM default"),
    ("Learning rate", "5e-5 · warmup 50 · cosine → 0", "full fine-tune, not LoRA"),
    ("Steps", "600", "~35–55 min on a free T4"),
    ("Gradient clip", "1.0", "long clips spike, this tames them"),
    ("Save / keep", "every 100 steps · last 3", "disconnect costs ≤100 steps"),
    ("Caps", "512 text · 1024 speech tokens", "1024 ≈ 40 s of audio"),
    ("Seed", "1337", "reproducible split"),
]

# --------------------------------------------------------------- eval prompts
EVAL_PROMPTS: list[tuple[str, str, str]] = [
    ("sheng_casual", "Sasa wewe, unajua vile mambo iko. Let me tell you, hii ni serious.",
     "the target register"),
    ("sheng_swahili", "Nilikuwa naenda kwa duka jana, nikapata rafiki yangu wa zamani.",
     "did pure Swahili survive?"),
    ("sheng_english", "Honestly speaking, hiyo meeting ilikuwa too long, but the budget is okay.",
     "English inside Swahili"),
    ("unseen_vocab", "Wakati wa kubadilisha passport, lazima ulete documents zote mpya.",
     "words never in the dataset"),
    ("long_form", "Habari yako? Leo nataka kukuambia story ya kazi…", "drift test"),
]

# ------------------------------------------------------------- transformers
TRANSFORMER_STEPS: list[tuple[str, str, str]] = [
    ("Tokenize", "\"sasa wewe\" → [412, 1188, …]", "text becomes integers; sub-word units keep rare words possible"),
    ("Embed", "each id → 2048 numbers", "learned vectors: similar meanings sit close together"),
    ("Position", "RoPE rotates by position", "without it, word order is invisible to attention"),
    ("Attend", "every token queries every earlier token", "the model decides what is relevant, causally masked"),
    ("Feed-forward", "per-token MLP + residual + norm", "where most parameters live; adds capacity"),
    ("Sample", "logits → probabilities → one token", "temperature, top-p, repetition penalty; repeat"),
]

# ------------------------------------------------------------------ shipping
SHIP_ROUTES: list[tuple[str, str, str]] = [
    ("/ui", "Gradio app", "Speak + Compare tabs"),
    ("/health", "JSON", "device, variants, what is loaded"),
    ("/voices", "JSON", "ft (fine-tune) and base (raw)"),
    ("/generate", "POST → wav", "text + knobs → audio/wav"),
    ("/compare", "POST → JSON", "both voices, base64 WAVs"),
]

# ------------------------------------------------------------ other languages
LANGUAGES: list[tuple[str, str, str, str]] = [
    ("Sheng", "Latin · sw + en", "sw", "this recipe; code-switching is the test"),
    ("Swahili", "Latin", "sw", "easiest: mostly accent + voice"),
    ("Kikuyu, Kamba, Luhya, Kisii, Meru", "Latin", "sw", "30–60 min of audio gets you a usable voice"),
    ("Kalenjin, Maasai, Turkana", "Latin", "sw", "same path; smaller data, more checkpoint listening"),
    ("Somali", "Latin / Arabic", "sw or ar", "Arabic id helps if the text is Arabic-script"),
    ("Amharic, Tigrinya", "Ge'ez", "—", "needs a tokenizer extension: the real research problem"),
]

# ------------------------------------------------------------------ roadmap
ROADMAP: list[tuple[str, str]] = [
    ("More data, not more steps", "21 min → 3 h is the single biggest quality jump"),
    ("Sentences, not paragraphs", "sentence-level chunking removes drift at inference"),
    ("An ASR judge", "Whisper or sauti-asr turns 'does it sound right' into CER"),
    ("LoRA on T3", "10× cheaper experiments once you know the data is right"),
    ("Speaker expansion", "one checkpoint per voice; the reference clip stays the interface"),
    ("A real product surface", "streaming endpoint, caching, per-user voice profiles"),
]

# --------------------------------------------------------------- deck outline
SECTIONS: list[tuple[str, str, str]] = [
    ("01", "Foundations", "What AI, machine learning and a training loop actually are"),
    ("02", "Speech & TTS", "Waveforms to words, and the six families of text-to-speech"),
    ("03", "LLMs & transformers", "Tokenization, embeddings, attention, sampling"),
    ("04", "Fine-tuning", "What it changes, what to freeze, and how it fails"),
    ("05", "The recipe", "Msingi-style Sheng model on a free T4, step by step"),
    ("06", "Proof", "Raw vs fine-tuned: the test that decides if it worked"),
    ("07", "Ship it", "Hugging Face, Modal, and the three test UIs"),
    ("08", "What's next", "Other Kenyan languages, limits, ethics"),
]
