---
license: cc0-1.0
language:
  - en
pipeline_tag: text-generation
tags:
  - text-generation
  - gpt
  - tiny-models
  - fairy-tales
  - folklore
  - project-gutenberg
  - cpu
---

# tinytale

tinytale is a small English story model trained from scratch on public-domain
fairy tales, folk tales, myths and children's literature from Project
Gutenberg. It is an experiment, not an assistant — it does not follow
instructions, it continues stories.

If you want it to fix your email, this is the wrong model. If you want to watch
a 129M-parameter transformer stumble through a fairy tale on your laptop, you
are in the right place.

## What it is

- **architecture** — decoder-only transformer, 24 layers · 640 dim · 10 heads · 512 context
- **parameters** — ~129M
- **vocab** — 8,192-token byte-level BPE
- **training** — 50,000 steps · ~204.8M tokens · ~6.8 epochs (2×T4, Kaggle)
- **best validation loss** — 3.3106 (step 49,750, `best.pt`)
- **hardware for inference** — any 8-core CPU; ~25 tok/s, ~1.2 GB RAM. No GPU needed.

## Training data

284 cleaned, deduplicated Project Gutenberg books (public domain) —
130,833,210 chars · 24,063,295 words · 7,133 whole stories. The 56-book base
corpus is preserved verbatim; the expansion is pinned by Gutenberg id and
sha256 in the [tinytale repo](https://github.com/varpsilon/tinytale)
(`data/expansion/`). No Gutenberg endorsement is implied.

## Measured quality

Frozen eval on 24 fixed story sparks × (greedy + 3 sampled seeds), 200 tokens
(in the repo under `eval/v1_baseline.json`):

| profile | loop rate | distinct-3 | tidy-end rate | EOS finish |
|---|---:|---:|---:|---:|
| greedy | **1.00** | 0.26 | 0.13 | 0.00 |
| sampled (t=0.8 k=40 p=0.95 rep=1.1) | 0.01 | 0.99 | 0.21 | 0.01 |

Read that table before reaching for the dials:

- **Never set temperature to 0.** Greedy decoding loops, every time.
- The model rarely emits EOS inside 200 tokens. Cap the length and trim to the
  last full sentence — `generate.py` in the repo does this for you.
- Expect repetition, plot drift, archaic diction and dated stereotypes from the
  source books. Review everything before you publish it.
- Not suitable for unsupervised child-facing or production entertainment claims.

## How to use

```bash
pip install torch tokenizers huggingface_hub
git clone https://github.com/varpsilon/tinytale && cd tinytale
hf download varepsilon/tinytale best.pt --local-dir .
python3 generate.py "Once upon a time" 200 0.8 40 0.95 1.1 42
```

Hand-picked showcase seed (best of a 14-candidate sweep — not typical):

```bash
python3 generate.py "Once upon a time" 400 0.9 40 0.95 1.1 33
```

`generate.py` finds `best.pt` at the repo root and verifies the tokenizer
signature on load.

## Files

| file | what |
|---|---|
| `best.pt` | trained checkpoint — weights + config + tokenizer signature (~516 MB) |
| `best.meta.json` | step / val loss / params / load time |
| `tokenizer/vocab_bpe.json` · `tokenizer/tokenizer.json` | matching BPE tokenizer |

## License

CC0-1.0 for the weights (the corpus is public domain and unencumbered).
Code and tokenizer live in the tinytale repo under its own license.

## Provenance

Source of truth: <https://github.com/varpsilon/tinytale> · issues welcome there.
Not affiliated with Project Gutenberg.
