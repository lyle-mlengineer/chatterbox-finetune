"""app - the Gradio UI and the HTTP API for the Sheng Chatterbox fine-tune.

``app.engine``  loads the weights (raw vs fine-tuned) and generates audio
``app.ui``      the Gradio Blocks layout shared by Colab, HF Spaces and Modal
``app.api``     FastAPI: /health /voices /prompts /generate /compare + UI at /ui
``app.__main__``  ``python -m app.ui`` / ``python -m app.api``
"""

from __future__ import annotations

__all__ = ["engine", "ui", "api"]
