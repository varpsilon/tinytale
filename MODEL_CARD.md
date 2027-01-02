---
license: cc0-1.0
language:
  - en
tags:
  - text-generation
  - gpt
  - tiny
  - fairy-tales
  - project-gutenberg
  - cpu
pipeline_tag: text-generation
---

# tinytale

A small English story model trained from scratch on public-domain fairy tales,
folk tales, myths, children's stories, adventure and school stories from
Project Gutenberg — plus honest metrics about what it can and cannot do.

This is an **experiment**, not a chat assistant and not a human author.

## Model details

| | |
|---|---|
| architecture | decoder-only transformer, 24 layers · 640 dim · 10 heads · 512 context |
| parameters | ~129M |
| vocab | 8,192-token byte-level BPE |
| training | 50,000 steps · ~204.8M tokens · ~6.8 epochs |
| best validation | `3.3106` (step 49,750, `best.pt`) |
| checkpoint step | 49,750 |
| device | trained on 2×T4 (Kaggle); inference on CPU is fine |

## Training data

284 cleaned, deduplicated Project Gutenberg books (public domain) —
130,833,210 chars · 24,063,295 words · 7,133 whole stories. The 56-book base
corpus is preserved verbatim; the expansion is pinned by Gutenberg id and
sha256 in the [tinytale repo](https://github.com/varpsilon/tinytale)
(`data/expansion/`). No Gutenberg endorsement is implied.

## Measured quality (do not skip this)

Frozen eval on 24 fixed story sparks × (greedy + 3 sampled seeds), 200 tokens
(`eval/v1_baseline.json` in the repo):

| profile | loop rate | distinct-3 | tidy-end rate | EOS finish |
|---|---:|---:|---:|---:|
| greedy | **1.00** | 0.26 | 0.13 | 0.00 |
| sampled (t=0.8 k=40 p=0.95 rep=1.1) | 0.01 | 0.99 | 0.21 | 0.01 |

- **Do not use temperature 0.** Greedy decoding loops, every time.
- The model rarely emits EOS inside 200 tokens; cap generation length and trim
  to the last full sentence (the repo's `generate.py` does this for you).
- Expect repetition, plot drift, archaic diction and dated stereotypes from the
  source books. Review everything before publishing.
- Not suitable for unsupervised child-facing or production entertainment claims.

## How to use

```bash
pip install torch tokenizers
# code + tokenizer live in the repo: https://github.com/varpsilon/tinytale
git clone https://github.com/varpsilon/tinytale && cd tinytale
python3 generate.py "Once upon a time" 200 0.8 40 0.95 1.1 42
```

Checkpoint file: `best.pt` (this repo). Tokenizer: `tokenizer/` (vocab_bpe.json
+ tokenizer.json, byte-level BPE, matches `best.pt`'s recorded signature).
`generate.py` auto-discovers `best.pt` at the repo root and verifies the
tokenizer signature on load. The `iniesta/` studio serves the model over HTTP/SSE
behind your own TLS proxy — see `docs/DEPLOY.md`.

Programmatic use:

```python
import torch
from generate import torch_load, load_matching_tokenizer
from model.transformer import GPT

state = torch_load("best.pt", map_location="cpu")
cfg = state.get("config") or {}
```

## Files

| file | what |
|---|---|
| `best.pt` | trained checkpoint (weights + config + tokenizer signature), ~516 MB |
| `best.meta.json` | step / val loss / params / load time |
| `tokenizer/vocab_bpe.json` · `tokenizer/tokenizer.json` | matching BPE tokenizer |

## License

CC0-1.0 for the weights (the corpus is public domain and unencumbered).
The tokenizer code and training pipeline are in the tinytale repo under its
own license. If you reuse this model, a credit is appreciated but not required.

## Provenance & contact

Source of truth: <https://github.com/varpsilon/tinytale> · issues welcome there.
Not affiliated with Project Gutenberg.
