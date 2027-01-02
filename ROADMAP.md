# TinyTale roadmap — from toy to world-class tiny story model

Honest scope: "world-class" here means **best-in-class for a ~200–400M parameter
public-domain story model** — not GPT-4. That's reachable with the budget we have.

## Where we are (v1, 50k steps)

| thing | now | problem |
|---|---|---|
| params | 129M | fine, but undertrained for its size |
| tokens seen | 204.8M (30.3M unique × 6.8 epochs) | **data-starved** (Chinchilla wants ~2.6B for 129M) |
| context | 512 tokens (~350 words) | short stories cut off; stories want 2k+ |
| arch | 2020-era: learned abs pos, LayerNorm, GELU, full MHA | easy 5–15% efficiency win on the table |
| tokenizer | BPE 8192 | small; 16k/32k compresses ~10–15% shorter |
| val loss | 3.3106 (ppl 27.4) | single metric, no generation evals |
| runtime | 2h48m on 2×T4 (20k tok/s) | plenty of headroom for bigger runs |

## Targets (v2 + big data + long context)

- val loss **~2.5–2.8** (ppl ~12–16), held-out **books** not just held-out stories
- 2048-token context, coherent 500–800 word stories
- <2% loop/repetition rate on a fixed prompt suite; 95%+ tidy sentence endings
- prompt adherence ≥4/5 on majority of prompts (LLM-judge + human spot-check)
- beats GPT-2-124M / SmolLM2-135M side-by-side on our story prompt suite

## Phases

### Phase 0 — measure first (1–2 days, no GPU)
- `eval.py`: held-out loss/ppl/BPB, fixed prompt suite (24 prompts × seeds ×
  decoding profiles), metrics: loop rate, distinct-n, tidy-end rate, finish
  reason, length, prompt-word adherence. Saved JSON report.
- Held-out split by **book** (new eval set) + keep current story-level val.
- Freeze v1 baseline samples as golden output.
- Tokenizer bake-off: 8k vs 16k vs 32k BPE on a 20MB sample (compression,
  round-trip, rare-word handling) before retraining anything.

### Phase 1 — corpus, 10–20× bigger (biggest lever)
- Target **400M–1B unique tokens** (~300–750M words) of English public-domain
  **fiction**: fairy/folk/myth, children's, adventure, school, mystery,
  historical, plus modern-era (pre-1931 in US) prose for less archaic style.
- Sources: full Project Gutenberg English fiction (~thousands of books),
  Standard Ebooks (CC0), Wikisource PD texts. Pin every download in manifests
  like `data/expansion/` already does. PD/CC0 only — no CC-BY-SA mixing.
- Pipeline upgrades: boilerplate strip (exists), OCR/Unicode cleanup, MinHash
  near-dedup across editions/anthologies, quality filter (drop drama/poetry/
  verse-heavy/front-matter), author/era balance caps, chapter/story segmentation.
- Retrain BPE (16k or 32k if bake-off wins) on the full corpus; rebuild cache.
- Store tokenized data as shards (large uint16 file + memmap).

### Phase 2 — architecture v2 + context 2048
- RoPE, RMSNorm, SwiGLU, QK-norm, tied embeddings (test), SDPA/flash already in.
- Sizes to evaluate: **~250M** sweet spot on T4; 400M if we rent a bigger GPU.
- Block 1024–2048 (RoPE), lower dropout (~0.1) since data is no longer scarce.
- Keep v1 weights loading in `generate.py`/`iniesta` until v2 passes evals;
  checkpoint cfg carries arch version so both load.

### Phase 3 — final training run
- 1–2B tokens, 1–2 epochs, cosine to 10%, warmup 1–2%, EMA weights optional,
  grad accumulation for larger effective batch, context curriculum 512→2048.
- Resume-safe already; add CSV/W&B logging + book-level val eval every N steps.
- Compute options:
  - **Kaggle 2×T4 (free, 30h/wk)**: 250M @ ~10k tok/s → 1B tokens ≈ 27h → 1–2 weeks
  - **Rent A100/L40S spot (~$0.5–1.5/h)**: 250M 1B tokens ≈ 7–10h ≈ **$10–20** ← recommended
  - **Rent H100 (~$2–3/h)**: 400M 2B tokens ≈ 15–25h ≈ **$50–80**

### Phase 4 — post-training & decoding polish
- Decoding stack already upgraded (penalties, no-repeat n-grams, variations).
- Optional best-of-N reranker (heuristic or small reward model) in the studio.
- Optional DPO on synthetic preference pairs to kill loops; only if eval-gated.
- SFT prompt→story pairs if prompt adherence lags.

### Phase 5 — production hardening (parallel)
- Model card + versioned releases (v1.0 → v2.0), eval gates in CI with golden prompts.
- CPU inference speed: int8/ONNX export benchmark; or small GPU endpoint.
- Serving: auth, rate limits, moderation, request logging, graceful cold start.
- Reproducibility: manifests, seeds, config snapshots pinned per checkpoint.

## Non-goals
- Chat/instruction following, multi-language, frontier-scale (7B+) quality.
- Chasing val loss on the same authors we trained on — generalization matters more.

## Success gate for v2
Beats v1 on every Phase 0 metric and passes side-by-side human review on 20 fixed
prompts. Anything short of that doesn't ship to `iniesta`.
