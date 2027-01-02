---
title: tinytale
emoji: 📖
colorFrom: amber
colorTo: yellow
sdk: gradio
app_file: app.py
pinned: false
license: cc0-1.0
---

# tinytale

*Source for a minimal web Space demo of tinytale. Not currently deployed* —
the free HF tier has no Gradio/Docker Spaces (they need PRO). If you upgrade,
`hf repos create varepsilon/tinytale --type space --sdk gradio --public` +
`hf upload varepsilon/tinytale . --repo-type space` and it goes live as-is.

*the little engine of tales* — a 129M-parameter English story model trained
from scratch on public-domain fairy tales, folk tales, myths and children's
literature from Project Gutenberg. Type a spark, get a story. CPU-only,
best validation 3.3106.

**Honest expectations**

- Keep temperature at 0.6 or above — greedy decoding loops every time.
- The model rarely emits EOS; stories are cut at the length cap and the
  ending is trimmed to the last full sentence.
- Expect repetition, plot drift and dated phrasing from the source books.
  It is an experiment, not an assistant.
- Not suitable for unsupervised child-facing or production entertainment claims.

**Links**

- weights: [varepsilon/tinytale](https://huggingface.co/varepsilon/tinytale) (CC0-1.0)
- code, training pipeline, measured evals: [github.com/varpsilon/tinytale](https://github.com/varpsilon/tinytale)

No prompts are stored or logged by the app itself. Hosting is provided by
Hugging Face Spaces (free CPU tier) — availability and uptime are best-effort.
