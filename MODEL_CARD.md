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

*the little engine of tales* — a small English story model trained from scratch on public-domain fairy tales and folklore. It does not follow instructions; it continues stories.

![license: CC0-1.0](https://img.shields.io/badge/license-CC0--1.0-green)
![params: 129M](https://img.shields.io/badge/params-129M-blue)
![best val loss: 3.3106](https://img.shields.io/badge/best%20val%20loss-3.3106-orange)
![runs on CPU](https://img.shields.io/badge/runs%20on-CPU-lightgrey)

## at a glance

| | |
|---|---|
| architecture | decoder-only transformer · 24 layers · 640 dim · 10 heads · 512 context |
| parameters | ~129M |
| vocab | 8,192-token byte-level BPE |
| training | 50,000 steps · ~204.8M tokens · ~6.8 epochs (2×T4, Kaggle) |
| **best checkpoint** | step 49,750 · val loss **3.3106** · `best.pt` |
| inference | ~25 tok/s on an 8-core CPU · ~1.2 GB RAM · loads in 1.7 s |
| corpus | 284 public-domain Project Gutenberg books · 130.8M chars · 24.06M words · 7,133 whole stories |

## is this for you?

Yes: you want a tiny, fully-offline model that continues fairy tales, and you are curious what a from-scratch 129M-parameter transformer sounds like.
No: you want an assistant, a factual answer, a tool that fixes your email, or something to hand unsupervised to a child. Review its output; it drifts off-plot and repeats motifs. It is an experiment, not an assistant.

## quickstart (verified from a clean clone)

```bash
pip install torch tokenizers huggingface_hub
git clone https://github.com/varpsilon/tinytale && cd tinytale
hf download varepsilon/tinytale best.pt config.json --local-dir .
python3 generate.py "Once upon a time" 400 0.9 40 0.95 1.1 33
```

The 33 in that command is the showcase seed (best of a 14-candidate sweep — not typical). `generate.py` finds `best.pt` at the repo root and verifies the tokenizer signature on load. The final story is always tidy: trimmed to the last full sentence, never mid-word.

## the showcase

```text
Once upon a time there were three brothers. They made a great noise,
which frightened the King and Queen and her brothers, and they ran to
hide themselves in the forest...

'Now you are in the right, and I am going to marry you.'
```

Full story, the exact sweep that picked it, and the reproduction command: [`samples/halo_seed33.md`](https://github.com/varpsilon/tinytale/blob/main/samples/halo_seed33.md).

## measured (do not skip this)

Frozen eval on 24 fixed story sparks × (greedy + 3 sampled seeds), 200 tokens — full JSON at [`eval/v1_baseline.json`](https://github.com/varpsilon/tinytale/blob/main/eval/v1_baseline.json):

| profile | loop rate | distinct-3 | tidy-end rate | EOS finish |
|---|---:|---:|---:|---:|
| greedy | **1.00** | 0.26 | 0.13 | 0.00 |
| sampled (t=0.8 k=40 p=0.95 rep=1.1) | 0.01 | 0.99 | 0.21 | 0.01 |

- **Never set temperature to 0.** Greedy decoding loops, every time.
- The model rarely emits EOS inside 200 tokens. Cap the length; `generate.py` trims to the last full sentence.
- Expect repetition, plot drift and dated phrasing from the source books. Review everything before you publish it.
- Not suitable for unsupervised child-facing or production entertainment claims.

Performance, measured on the development machine (8-core CPU, CPU-only torch) — [`eval/v1_bench.json`](https://github.com/varpsilon/tinytale/blob/main/eval/v1_bench.json): cold load **1.7 s** · **~25 tok/s** · **1.2 GB** peak resident memory.

## training data

284 cleaned, deduplicated Project Gutenberg books (public domain) — 130,833,210 chars · 24,063,295 words · 7,133 whole stories. The 56-book base corpus is preserved verbatim; the expansion is pinned by Gutenberg id and sha256 in the [tinytale repo](https://github.com/varpsilon/tinytale) (`data/expansion/`). No Gutenberg endorsement is implied.

## files

| file | what |
|---|---|
| `best.pt` | trained checkpoint — weights + config + tokenizer signature (~516 MB) |
| `best.meta.json` | step / val loss / params / load time |
| `tokenizer/vocab_bpe.json` · `tokenizer/tokenizer.json` | matching BPE tokenizer |

## license

CC0-1.0 for the weights (the corpus is public domain and unencumbered). Code and tokenizer live in the tinytale repo under its own license.

## provenance

Source of truth: <https://github.com/varpsilon/tinytale> · issues welcome there · not affiliated with Project Gutenberg.
