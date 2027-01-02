# tinytale

a small english story model trained from scratch on public-domain fairy tales, folk tales, myths, children's stories, adventure and school stories — plus a CLI to write with it.

![license: CC0-1.0](https://img.shields.io/badge/license-CC0--1.0-green)
![params: 129M](https://img.shields.io/badge/params-129M-blue)
![best val loss: 3.3106](https://img.shields.io/badge/best%20val%20loss-3.3106-orange)
![runs on CPU](https://img.shields.io/badge/runs%20on-CPU-lightgrey)

**the weights live on the Hub →** [varepsilon/tinytale](https://huggingface.co/varepsilon/tinytale) (public, CC0-1.0)

Project layout:

- training/data pipeline and checkpoint format — this repo root

## status

| | |
|---|---:|
| corpus | 130,833,210 chars · 24,063,295 words · 7,133 stories · 284 books |
| model | ~129M params · 24 layers · 640 dim · 10 heads · 512 context |
| vocab | 8,192-token byte-level BPE |
| training | 50,000 steps · 204.8M tokens · ~6.8 epochs |
| best validation | `3.3106` |
| release checkpoint | [varepsilon/tinytale](https://huggingface.co/varepsilon/tinytale) (public, CC0-1.0) |

The 56-book base corpus is preserved verbatim and expanded 5.0× with pinned, cleaned, deduplicated Project Gutenberg books (`data/expansion/`).

## write with it

`best.pt` is not tracked by git (516 MB) — download it from the Hub into the repo root:

```bash
pip install torch tokenizers huggingface_hub
hf download varepsilon/tinytale best.pt config.json --local-dir .
```

One-shot example (root checkpoint):

```bash
python3 generate.py "Once upon a time" 400 0.9 40 0.95 1.1 33
```

That seed is the showcase — best of a 14-candidate sweep. The story it prints: [`samples/halo_seed33.md`](samples/halo_seed33.md).

Livelier sampling, or several takes at once:

```bash
python3 generate.py "Once upon a time" --frequency-penalty 0.4 --no-repeat-ngram 8 --variations 3 --save tale.txt
```

Final story is always tidy: trimmed to the last full sentence, never mid-word.
`--save` with `--variations N` writes `NAME-1.txt ... NAME-N.txt`.

## measured (v1)

No vibes, just numbers — every file referenced here is in the repo.

| | |
|---|---:|
| bench hardware | this machine · 8 CPU cores · CPU-only torch |
| cold load of `best.pt` | 1.7 s |
| throughput | ~25.5 tok/s greedy · ~24.5 tok/s sampled |
| peak resident memory | 1.2 GB |
| eval (`eval.py`) | 24 fixed sparks × (greedy + 3 sampled seeds), 200 tokens |

Generation-side quality, from `eval/v1_baseline.json` (2027-01-02):

| profile | loop rate | distinct-3 | tidy-end rate | EOS finish |
|---|---:|---:|---:|---:|
| greedy | **1.00** | 0.26 | 0.13 | 0.00 |
| sampled (t=0.8 k=40 p=0.95 rep=1.1) | 0.01 | 0.99 | 0.21 | 0.01 |

The honest read: sampled mode never loops, greedy mode always does; almost
nothing finishes cleanly inside 200 tokens. That is the known cost of this
experiment — read `samples/v1_smoke.md` for five real outputs. Quality is the
next lever, not more docs.

Reproduce: `python3 eval.py --checkpoint best.pt --out eval/v1_baseline.json`
(96 generations · ~40 min CPU) and `python3 bench.py --checkpoint best.pt --out eval/v1_bench.json`.

## key pieces

| path | what |
|---|---|
| `config.py` | model + training hyperparameters (`MAX_STEPS = 50000`) |
| `train.py` | training loop, AMP, DDP, token cache, atomic checkpoints |
| `generate.py` | checkpoint loading, KV-cached sampling, clean endings |
| `split_data.py` | story-aware 90/10 split, EOS-separated docs |
| `prepare_corpus.py` | expansion pipeline: clean, segment, dedup, select, report |
| `eval.py` / `bench.py` | generation-quality eval & performance benchmarks (frozen results in `eval/`) |
| `samples/v1_smoke.md` | five real generations (recorded before the web app was removed) |
| `samples/halo_seed33.md` | the hand-picked showcase seed and its story |
| `tokenizer/` | byte-level BPE tokenizer |
| `data/processed/` | prepared train/val split (gzipped) |
| `data/expansion/` | pinned candidates, manifests, reports, base snapshot |
| `data/raw/` | the 284-book source corpus (public domain) |

## sources & limits

Source texts are public-domain Project Gutenberg works; the expansion is pinned by Gutenberg id and sha256 in `data/expansion/fetch_manifest.json`. No Gutenberg endorsement is implied.

TinyTale is an experimental story model, not a human author. Expect repetition, repetition of motifs, plot drift, and outdated stereotypes from old books. Always review before publishing; do not use it unsupervised for child-facing or production entertainment claims.
