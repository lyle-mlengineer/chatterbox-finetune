"""``python -m app ui`` (Gradio) or ``python -m app api`` (FastAPI + UI at /ui)."""

from __future__ import annotations

import sys

USAGE = """usage: python -m app <ui|api> [options]

  ui   --model-dir DIR [--share] [--port 7860]   Gradio UI
  api  --model-dir DIR [--port 8000]             FastAPI + Gradio at /ui
"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help", "help"}:
        print(USAGE)
        return 0 if argv else 2

    mode, rest = argv[0], argv[1:]
    if mode == "ui":
        from .ui import main as ui_main

        ui_main(rest)
        return 0
    if mode == "api":
        from .api import create_app

        import uvicorn

        port = 8000
        model_dir = None
        it = iter(rest)
        for arg in it:
            if arg == "--port":
                port = int(next(it))
            elif arg == "--model-dir":
                model_dir = next(it)
        uvicorn.run(create_app(model_dir), host="0.0.0.0", port=port)
        return 0

    print(f"unknown mode {mode!r}\n{USAGE}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
