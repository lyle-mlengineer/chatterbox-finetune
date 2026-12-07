---
title: Sheng TTS - Chatterbox fine-tune
emoji: 🎙️
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
short_description: Sheng (Swahili + English) text to speech, raw vs fine-tuned
---

# Sheng TTS - Chatterbox fine-tune

Swahili + English code-switched speech from a Chatterbox T3 fine-tune, with the
raw model next to it so you can hear the difference.

Set these Space variables (Settings → Variables and secrets):

| variable | default | meaning |
|---|---|---|
| `SHENG_HF_REPO` | `lyle-mlengineer/chatterbox-sheng` | your exported model repo |
| `SHENG_DEVICE` | `cuda` | `cpu` on the free tier (slow, but it runs) |
| `HF_TOKEN` (secret) | – | only needed if the model repo is private |

The `app.py` here imports the `app/` package from this same folder, so copy
`app/` (and `src/` if you need the CLI) into the Space repo alongside this file.

A CPU Space renders roughly 1 s of audio every 20-40 s. For interactive use,
pick a GPU space (T4 small) or deploy on Modal instead - see the repo README.
