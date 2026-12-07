"""Small HTTP surface for the Sheng model, plus the Gradio UI mounted at ``/ui``.

One FastAPI app, used by Modal (``deploy/modal_app.py``) and runnable locally:

    uvicorn app.api:app --port 8000          # UI at http://localhost:8000/ui

Endpoints
---------
GET  /health          what is loaded, where the weights came from
GET  /voices          the variants you can ask for
GET  /prompts         the built-in demo sentences
POST /generate        {text, variant, exaggeration, cfg_weight, temperature, language_id}
                      -> audio/wav
POST /compare         same body -> multipart-free JSON with base64 wavs per variant
"""

# NOTE: no `from __future__ import annotations` here on purpose - FastAPI reads the
# *real* request-model objects from the signature. With postponed annotations and the
# models defined inside create_app(), get_type_hints cannot resolve them and every
# body field silently becomes a query parameter (422 on a valid JSON body).

import base64
import io
import os
from pathlib import Path
from typing import Any

from .engine import DEMO_PROMPTS, TTSEngine, find_model_dir


def _wav_bytes(audio, sr: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def create_app(model_dir: str | os.PathLike[str] | None = None, device: str | None = None, *, mount_ui: bool = True):
    """Build the FastAPI app. Imported lazily so `app.ui` alone stays light."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse, Response
    from pydantic import BaseModel, Field

    engine = TTSEngine(find_model_dir(model_dir), device)
    app = FastAPI(title="Sheng TTS", version="1.0.0", description="Chatterbox T3 fine-tuned on Sheng")

    class GenerateRequest(BaseModel):
        text: str = Field(..., min_length=1, max_length=600)
        variant: str = "ft"
        exaggeration: float = 0.5
        cfg_weight: float = 0.5
        temperature: float = 0.8
        language_id: str = "sw"
        reference_wav: str | None = None

    def _knobs(req: GenerateRequest) -> dict[str, Any]:
        return {
            "exaggeration": req.exaggeration,
            "cfg_weight": req.cfg_weight,
            "temperature": req.temperature,
            "language_id": req.language_id,
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        from sheng_chatterbox.loader import describe_support

        return {
            "status": "ok",
            "model_dir": str(engine.model_dir),
            "device": engine.device,
            "variants": {v.key: v.t3_file for v in engine.variants},
            "loaded": engine.loaded,
            "chatterbox": describe_support(),
        }

    @app.get("/voices")
    def voices() -> dict[str, Any]:
        return {
            "default": engine.variants[0].key if engine.variants else None,
            "voices": [{"key": v.key, "label": v.label, "note": v.note} for v in engine.variants],
        }

    @app.get("/prompts")
    def prompts() -> dict[str, list[dict[str, str]]]:
        return {"prompts": [{"label": label, "text": text} for label, text in DEMO_PROMPTS]}

    @app.post("/generate")
    def generate(req: GenerateRequest):
        try:
            sr, audio = engine.generate(
                req.text,
                variant=req.variant,
                reference_wav=req.reference_wav,
                **_knobs(req),
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - surface a 500 with a readable message
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        wav = _wav_bytes(audio, sr)
        return Response(
            content=wav,
            media_type="audio/wav",
            headers={
                "X-Audio-Seconds": f"{len(audio) / float(sr):.2f}",
                "X-Variant": req.variant,
                "Content-Disposition": 'inline; filename="sheng.wav"',
            },
        )

    @app.post("/compare")
    def compare(req: GenerateRequest) -> JSONResponse:
        try:
            renders = engine.compare(
                req.text, reference_wav=req.reference_wav, **_knobs(req)
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:  # no weights on this box, or every variant failed
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        payload = {
            "text": req.text,
            "clips": {
                key: {
                    "seconds": round(len(audio) / float(sr), 2),
                    "sample_rate": sr,
                    "wav_base64": base64.b64encode(_wav_bytes(audio, sr)).decode("ascii"),
                }
                for key, (sr, audio) in renders.items()
            },
        }
        return JSONResponse(payload)

    if mount_ui:
        try:
            import gradio as gr

            from .ui import _style_args, build_demo

            demo = build_demo(engine, title="Sheng TTS")
            _, launch_kwargs = _style_args()
            app = gr.mount_gradio_app(app, demo, path="/ui", **launch_kwargs)
        except Exception as exc:  # noqa: BLE001 - the API must survive a UI import error
            app.state.ui_error = str(exc)

    app.state.engine = engine
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))

# Uvicorn target (factory form so the model only loads inside the server process):
#   uvicorn app.api:create_app --factory --port 8000
