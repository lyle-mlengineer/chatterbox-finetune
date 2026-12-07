# Presentation assets

Four deliverables, one source of truth. Rebuild any of them with one command.

| file | what it is | pages / slides |
|---|---|---|
| `chatterbox-sheng-deck.pdf` | the presentation, 16:9, as PDF (share this one) | 49 |
| `chatterbox-sheng-deck.pptx` | the same deck, editable in PowerPoint / Keynote / Slides | 49 |
| `chatterbox-sheng-handbook.pdf` | the written companion: same material, more prose, in PDF | 21 |
| `chatterbox-sheng-handbook.docx` | the handbook, editable in Word / LibreOffice / Docs | 21 |

## Rebuild

```bash
python slides/deck_slides.py     # -> chatterbox-sheng-deck.pptx
python slides/handbook.py        # -> chatterbox-sheng-handbook.docx

# PDFs (LibreOffice must be installed; it is the only reliable pptx->pdf on Windows)
soffice --headless --convert-to pdf --outdir slides slides/chatterbox-sheng-deck.pptx
soffice --headless --convert-to pdf --outdir slides slides/chatterbox-sheng-handbook.docx
```

On Windows the binary is `"C:/Program Files/LibreOffice/program/soffice.exe"`.

## How it is put together

```
content.py     palette, titles, and every fact the two documents share
build_deck.py  the layout engine: 16:9 canvas, hand-drawn tables, code panels,
               section dividers, footers with page numbers
deck_part1.py  slides 1–24: foundations, speech & TTS, transformers
deck_part2.py  slides 25–49: fine-tuning, the recipe, proof, shipping, next steps
deck_slides.py assembles both halves and saves the pptx
docx_kit.py    docx styling: cover block, headings, code blocks, tables, callouts,
               TOC field, page-number fields
handbook.py    the handbook content (12 chapters + glossary)
```

Editing rules that keep it looking professional:

* **Never type a number twice.** Hyperparameters, the eval prompt set, the model anatomy
  and the language table all live in `content.py`; change them once and both documents
  follow.
* One idea per slide, one headline, no bullet walls. If a slide needs a second headline,
  it needs two slides.
* Tables are drawn from rectangles, not pptx table objects, so hairlines and padding are
  identical in PowerPoint and in the LibreOffice-rendered PDF.
* Keep the footer (`Chatterbox → Sheng · Msingi-style TTS recipe` + page number) on every
  content slide — it is what makes the deck feel like one document.

## Deck outline

01 Foundations · 02 Speech & TTS · 03 LLMs & transformers · 04 Fine-tuning ·
05 The recipe · 06 Proof (raw vs fine-tuned) · 07 Ship it (Hugging Face, Modal, UIs) ·
08 What's next (other Kenyan languages, limits, ethics)

## Presenting it

* The deck is designed to be spoken over, not read: each slide is one beat, and the
  section dividers are the pause points. Roughly 35–45 minutes at a relaxed pace.
* Sections 01–04 are the beginner on-ramp; if the audience is technical, start at 04 and
  use 01–03 as reference.
* The strongest moment is the **Compare** tab in one of the UIs (Colab, Space or Modal).
  Open it live for section 06 instead of describing it.
