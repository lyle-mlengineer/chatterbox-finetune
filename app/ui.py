"""The Gradio app: one UI, used on Colab, on a Hugging Face Space and on Modal.

Two tabs does everything a beginner needs:

* **Speak** - pick a voice (fine-tune or raw), type Sheng, listen.
* **Compare** - the same sentence from both models, side by side, so the
  "does the fine-tune actually help?" question is answered by your ears.

The engine is passed in, so the exact same code runs behind a Colab cell, a
Space and a Modal container.

    python -m app.ui --model-dir ./model --share      # local / Colab
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from .engine import DEMO_PROMPTS, LANGUAGE_CHOICES, TTSEngine, find_model_dir

CSS = """
.gradio-container { max-width: 1080px !important; }
#title h1 { font-size: 1.6rem; margin-bottom: .1rem; }
#title p { color: #6b7280; margin-top: 0; }
.tag { display:inline-block; padding:2px 8px; border-radius:999px; font-size:.72rem;
       background:#ecfdf5; color:#065f46; border:1px solid #a7f3d0; margin-left:6px; }
"""

INTRO = """
### Sheng TTS - raw model vs fine-tune
Type a sentence the way people actually talk in Nairobi. `sw` is the matrix
language; English words ride along inside it. Keep prompts under ~200 characters:
the fine-tune was trained on short clips.
"""


def _gradio_major() -> int:
    """Gradio 6 moved `theme`/`css` from Blocks() to launch(); support both."""
    try:
        import gradio as gr

        return int(str(gr.__version__).split(".")[0])
    except Exception:  # noqa: BLE001
        return 5


def _style_args() -> tuple[dict, dict]:
    """(kwargs for Blocks, kwargs for launch/mount) depending on the gradio version."""
    import gradio as gr

    theme = gr.themes.Soft(primary_hue="emerald") if hasattr(gr, "themes") else "soft"
    if _gradio_major() >= 6:
        return {}, {"css": CSS, "theme": theme}
    return {"css": CSS, "theme": theme}, {}


def _fmt_status(engine: TTSEngine) -> str:
    variant_text = " · ".join(f"`{v.key}` = {v.label}" for v in engine.variants)
    return f"{engine.status()}\n\n{variant_text}"


def build_demo(engine: TTSEngine, *, title: str = "Sheng TTS", share_note: str = ""):
    """Construct the Blocks app around a ready engine."""
    import gradio as gr

    choices = [(v.label, v.key) for v in engine.variants]
    default_variant = choices[0][1] if choices else "ft"
    status = _fmt_status(engine)
    default_ref = engine.reference_path()

    blocks_kwargs, launch_kwargs = _style_args()
    with gr.Blocks(title=title, **blocks_kwargs) as demo:
        gr.Markdown(f"# {title}\n<span class='tag'>Chatterbox T3</span> {share_note}", elem_id="title")
        gr.Markdown(INTRO)
        if len(engine.variants) < 2:
            gr.Markdown(
                "> ⚠️ Only one T3 file was found, so there is nothing to compare against. "
                "Export both the fine-tuned `t3_cfg.safetensors` and the base "
                "`t3_mtl23ls_v2.safetensors` into the model directory."
            )

        with gr.Tab("Speak"):
            with gr.Row():
                with gr.Column(scale=3):
                    text = gr.Textbox(
                        label="What should it say?",
                        value=DEMO_PROMPTS[0][1],
                        lines=4,
                        placeholder="Sasa wewe, unajua vile mambo iko...",
                    )
                    with gr.Row():
                        variant = gr.Dropdown(
                            label="Voice", choices=choices, value=default_variant, scale=2
                        )
                        language = gr.Dropdown(
                            label="Language id",
                            choices=list(LANGUAGE_CHOICES.keys()),
                            value="Sheng / Swahili (sw)",
                            scale=2,
                        )
                    reference = gr.Audio(
                        label="Reference voice (optional) - 6-10 s of the voice to copy",
                        type="filepath",
                        value=default_ref,
                    )
                    go = gr.Button("Generate", variant="primary")
                with gr.Column(scale=2):
                    out_audio = gr.Audio(label="Output", type="filepath", autoplay=True)
                    with gr.Accordion("Advanced knobs", open=False):
                        exaggeration = gr.Slider(
                            0.0, 2.0, value=0.5, step=0.05,
                            label="Exaggeration (emotion)",
                            info="0.5 is what training used. Higher = more dramatic, less stable.",
                        )
                        cfg_weight = gr.Slider(
                            0.0, 1.0, value=0.5, step=0.05,
                            label="CFG weight",
                            info="Lower (~0.3) keeps a fast speaker's pacing.",
                        )
                        temperature = gr.Slider(
                            0.05, 1.5, value=0.8, step=0.05,
                            label="Temperature (sampling randomness)",
                            info="Lower = more repeatable, higher = more varied.",
                        )
                        gr.Markdown(
                            "Fix the knobs at `0.5 / 0.5 / 0.8` when judging the model "
                            "itself - otherwise you are comparing settings, not voices."
                        )

            def _speak(text_value, variant_key, lang_label, ref, exag, cfg, temp):
                sr, audio = engine.generate(
                    text_value,
                    variant=variant_key,
                    reference_wav=ref,
                    exaggeration=exag,
                    cfg_weight=cfg,
                    temperature=temp,
                    language_id=LANGUAGE_CHOICES.get(lang_label, "sw"),
                )
                import soundfile as sf

                path = Path(tempfile.mkdtemp(prefix="sheng_tts_")) / "out.wav"
                sf.write(str(path), audio, sr)
                seconds = len(audio) / float(sr)
                return str(path), f"`{variant_key}` · {seconds:.1f} s of audio · {sr} Hz"

            details = gr.Textbox(label="Details", interactive=False)
            go.click(
                _speak,
                inputs=[text, variant, language, reference, exaggeration, cfg_weight, temperature],
                outputs=[out_audio, details],
                show_progress="full",
            )

        with gr.Tab("Compare (raw vs fine-tuned)"):
            gr.Markdown(
                "Same sentence, same reference clip, same knobs - only the T3 weights change. "
                "Listen for: does the fine-tune say *Sheng* rather than *Swahili with an accent*, "
                "and does it still read words it never saw in training?"
            )
            cmp_text = gr.Textbox(label="Sentence", value=DEMO_PROMPTS[2][1], lines=3)
            with gr.Row():
                cmp_ref = gr.Audio(label="Reference voice (optional)", type="filepath", value=default_ref)
                with gr.Column():
                    cmp_exag = gr.Slider(0.0, 2.0, value=0.5, step=0.05, label="Exaggeration")
                    cmp_cfg = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="CFG weight")
            cmp_go = gr.Button("Render both", variant="primary")
            cmp_details = gr.Textbox(label="Render log", interactive=False, lines=2)
            audio_outputs = []
            with gr.Row():
                for v in engine.variants:
                    with gr.Column():
                        gr.Markdown(f"#### {v.label}\n`{v.t3_file}`")
                        audio_outputs.append(gr.Audio(label=v.key, type="filepath", autoplay=False))

            def _compare(text_value, ref, exag, cfg, keys=[v.key for v in engine.variants]):
                import soundfile as sf

                renders = engine.compare(
                    text_value, reference_wav=ref, exaggeration=exag, cfg_weight=cfg, temperature=0.8
                )
                folder = Path(tempfile.mkdtemp(prefix="sheng_ab_"))
                paths, lines = [], []
                for key in keys:
                    if key not in renders:
                        paths.append(None)
                        lines.append(f"{key}: failed")
                        continue
                    sr, audio = renders[key]
                    p = folder / f"{key}.wav"
                    sf.write(str(p), audio, sr)
                    paths.append(str(p))
                    lines.append(f"{key}: {len(audio) / float(sr):.1f} s")
                return (*paths, " · ".join(lines))

            cmp_go.click(
                _compare,
                inputs=[cmp_text, cmp_ref, cmp_exag, cmp_cfg],
                outputs=[*audio_outputs, cmp_details],
                show_progress="full",
            )

        with gr.Tab("How this model was made"):
            gr.Markdown(
                """
| piece | what it does | trained? |
|---|---|---|
| voice encoder (`ve.pt`) | turns a reference clip into a 256-d speaker vector | frozen |
| **T3 (`t3_cfg.safetensors`)** | text tokens -> speech tokens (0.5B Llama) | **fine-tuned** |
| `s3gen.pt` | speech tokens -> 24 kHz waveform | frozen |

Only T3 learns. That is why the audio quality cannot regress while the accent,
timbre and language behaviour change.

```bash
# the whole recipe, on a free Colab T4
sheng-chatterbox all --profile t4 --allow-small-gpu --ab
```
                """
            )
            gr.Markdown(f"**Environment**\n\n```\n{status}\n```")

    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gradio UI for the Sheng fine-tune")
    parser.add_argument("--model-dir", default=None, help="dir with ve.pt/s3gen.pt + T3 file(s)")
    parser.add_argument("--device", default=None, help="cuda | cpu")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    parser.add_argument("--share", action="store_true", help="public gradio.live link (Colab)")
    parser.add_argument("--title", default="Sheng TTS - Chatterbox fine-tune")
    args = parser.parse_args(argv)

    engine = TTSEngine(find_model_dir(args.model_dir), args.device)
    demo = build_demo(engine, title=args.title)
    _, launch_kwargs = _style_args()
    demo.queue(max_size=8).launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        **launch_kwargs,
    )


if __name__ == "__main__":
    main()
