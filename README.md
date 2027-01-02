# tinytale

a small english story model trained from scratch on public-domain fairy tales, folk tales, myths, children's stories, adventure and school stories — plus a tiny local writing room to write with it.

Project layout:

- training/data pipeline and checkpoint format — this repo root
- `inkwell/` — inkwell, the writing room: a tiny web app for the trained checkpoint

## status

| | |
|---|---:|
| corpus | 130,833,210 chars · 24,063,295 words · 7,133 stories · 284 books |
| model | ~129M params · 24 layers · 640 dim · 10 heads · 512 context |
| vocab | 8,192-token byte-level BPE |
| training | 50,000 steps · 204.8M tokens · ~6.8 epochs |
| best validation | `3.3106` |
| release checkpoint | not committed — bring your own `best.pt` |

The 56-book base corpus is preserved verbatim and expanded 5.0× with pinned, cleaned, deduplicated Project Gutenberg books (`data/expansion/`).

## write with it

`best.pt` is not tracked by git. Put a trained checkpoint at the repo root:

```bash
pwd
# tinytale/best.pt
```

The writing room:

```bash
cd inkwell
./run.sh
```

One-shot example (root checkpoint):

```bash
python3 generate.py "Once upon a time" 400 0.8 40 0.95 1.1 42
```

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
next lever (see ROADMAP.md), not more docs.

Reproduce: `python3 eval.py --checkpoint best.pt --out eval/v1_baseline.json`
(96 generations · ~40 min CPU) and `python3 bench.py --checkpoint best.pt --out eval/v1_bench.json`.

## deploy

`inkwell` runs anywhere behind a TLS proxy — security headers,
rate limiting, optional bearer auth, host allow-list, health check, and a
Docker image are included.

```bash
docker build -t inkwell .
docker run --rm -d --name inkwell -p 127.0.0.1:8020:8020 \
  -v "$PWD:/models:ro" -e INKWELL_CHECKPOINT_DIR=/models \
  -e INKWELL_ALLOWED_HOSTS=inkwell.example.com inkwell
```

Full playbook (Caddy/nginx+basic auth, systemd, compose, env vars, checklist):
**[docs/DEPLOY.md](docs/DEPLOY.md)**

## train it

On Kaggle 2×T4:

```bash
git clone https://github.com/varpsilon/tinytale.git
cd tinytale
PYTHONUNBUFFERED=1 python3 -m torch.distributed.run --standalone --nproc_per_node=2 train.py
```

Training builds the token cache from the gzipped split automatically and resumes from `checkpoints_bpe/model.pt` when present. Single GPU fallback:

```bash
python3 train.py
```

## key pieces

| path | what |
|---|---|
| `config.py` | model + training hyperparameters (`MAX_STEPS = 50000`) |
| `train.py` | training loop, AMP, DDP, token cache, atomic checkpoints |
| `generate.py` | checkpoint loading, KV-cached sampling, clean endings |
| `split_data.py` | story-aware 90/10 split, EOS-separated docs |
| `prepare_corpus.py` | expansion pipeline: clean, segment, dedup, select, report |
| `eval.py` / `bench.py` | generation-quality eval & performance benchmarks (frozen results in `eval/`) |
| `samples/v1_smoke.md` | five real generations from the inkwell HTTP API |
| `Dockerfile` · `docker-compose.example.yml` · `docs/DEPLOY.md` | production deployment path |
| `tokenizer/` | byte-level BPE tokenizer |
| `data/processed/` | prepared train/val split (gzipped) |
| `data/expansion/` | pinned candidates, manifests, reports, base snapshot |
| `inkwell/` | the writing room (web app) |

## sources & limits

Source texts are public-domain Project Gutenberg works; the expansion is pinned by Gutenberg id and sha256 in `data/expansion/fetch_manifest.json`. No Gutenberg endorsement is implied.

TinyTale is an experimental story model, not a human author. Expect repetition, repetition of motifs, plot drift, and outdated stereotypes from old books. Always review before publishing; do not use it unsupervised for child-facing or production entertainment claims.
