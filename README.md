# TinyTale

A ~101M-parameter GPT-style transformer trained from scratch on seven public-domain English fairy-tale collections: **2,440,794 characters** across **502 stories** (1.85× the original corpus), 463,511 words. Character-level tokenizer (79 tokens), AdamW with warmup + cosine decay, mixed-precision CUDA training, and temperature + top-k generation.

## corpus

| Collection | Stories | Characters |
|---|---:|---:|
| Grimm's Fairy Tales | 51 | 467,356 |
| Andersen's Fairy Tales | 18 | 298,294 |
| Aesop's Fables | 284 | 195,893 |
| English Fairy Tales (Joseph Jacobs) | 43 | 264,553 |
| The Fairy Book (Dinah Maria Mulock) | 36 | 654,526 |
| Celtic Fairy Tales (Joseph Jacobs) | 26 | 310,925 |
| More English Fairy Tales (Joseph Jacobs) | 44 | 249,090 |
| **Total** | **502** | **2,440,794** |

The corpus is English-only. Each book is cut at Project Gutenberg markers and book-specific front/back anchors, then stripped of illustration captions, decorative separators, page numbers, footnotes, TOC/front matter, HTML tags, and emphasis markup. Typography is normalized to ASCII. `data/processed/manifest.json` records every story's title and character offsets.

The 90/10 split is **story-aware and balanced per book** (deterministic seed 42): 24 whole validation stories, ~10% of each book, never cutting through a story or word.

- Train: 2,197,229 chars
- Validation: 243,708 chars

## what's here

- `config.py` — hyperparameters: `VOCAB_SIZE=79`, `BLOCK_SIZE=256`, `BATCH_SIZE=32`, `N_EMBD=512`, `N_HEAD=8`, `N_LAYER=32`, `DROPOUT=0.1`; `LEARNING_RATE=3e-4`, `MIN_LR=3e-5`, `WARMUP_STEPS=300`, `WEIGHT_DECAY=0.1`, `BETAS=(0.9, 0.95)`, `GRAD_CLIP=1.0`; `MAX_STEPS=30000`, `EVAL_INTERVAL=500`, `EVAL_ITERS=20`, `SAVE_INTERVAL=1000`.
- `prepare_data.py` — cleans and combines the seven raw books, segments each into stories, writes `data/processed/combined.txt` and `data/processed/manifest.json`.
- `split_data.py` — reads the manifest and holds out whole stories per book (~10% of each book's characters), writing `data/processed/train.txt` and `data/processed/val.txt`.
- `tokenizer/` — character-level tokenizer; `train_tokenizer.py` builds `vocab.json` from the full cleaned corpus (zero OOV on train and validation).
- `model/transformer.py` — `TaleWizard` (aliased `GPT`, 101,089,359 params): token + positional embeddings, 32 `MagicBlock` layers (causal scaled-dot-product attention via SDPA + 4× GELU MLP), final LayerNorm, linear head; GPT-2-style initialization with residual-scaled output projections.
- `train.py` — AdamW on weight matrices (weight decay 0.1; no decay on biases/LayerNorm), fused on CUDA, warmup + cosine LR, gradient clipping, AMP (bf16 when supported, else fp16 with GradScaler), fixed evenly-spaced evaluation windows; atomic resume checkpoint at `checkpoints/model.pt` and best-by-validation model at `checkpoints/best.pt`.
- `generate.py` — samples with temperature and top-k; prefers `checkpoints/best.pt` and falls back to `checkpoints/model.pt`.

## how it goes

1. `python3 prepare_data.py` → `data/processed/combined.txt` + `manifest.json`
2. `python3 split_data.py` → `train.txt` + `val.txt`
3. `python3 tokenizer/train_tokenizer.py` → `tokenizer/vocab.json`
4. `python3 train.py` → `checkpoints/model.pt` + `checkpoints/best.pt` (30K steps, 8,192 tokens/step; best-by-validation weights are kept separately, so `MAX_STEPS` can be lowered or raised via env without losing the best model)
5. `python3 generate.py "Once upon a time" 500 0.8 40`

## Kaggle GPU notes

- Runs on CUDA automatically: bf16 on Ampere+ GPUs (L4/A100), fp16 + GradScaler on T4; uses one GPU (GPU 0) by default.
- Training is resumable: re-running `train.py` restores model, optimizer, scaler, step, and best validation loss from `checkpoints/model.pt`. On interruption it saves a resume checkpoint.
- `checkpoints/model.pt` is ~1.2 GB (model + optimizer state); `checkpoints/best.pt` is ~386 MB (weights only) and is what `generate.py` uses.
- Runtime overrides via environment variables: `MAX_STEPS`, `EVAL_INTERVAL`, `EVAL_ITERS`, `SAVE_INTERVAL`, `LOG_INTERVAL`, `BATCH_SIZE`, `BLOCK_SIZE`, `CHECKPOINT_DIR`.
- Example time-budgeted run: `MAX_STEPS=8000 SAVE_INTERVAL=500 python3 train.py`, then raise `MAX_STEPS` and re-run to continue.
- Dataset pipeline: `prepare_data.py`, `split_data.py`, `tokenizer/train_tokenizer.py` need only Python + PyTorch (`torch>=2.1`); no GPU is required.
