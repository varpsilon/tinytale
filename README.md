# TinyTale

a ~129M-parameter byte-level BPE GPT trained from scratch on english fairy tales, folk tales, fantasy, children's stories, adventure and school novels. 56 public-domain Gutenberg books, 2,298 stories, 4,936,552 words, 26,164,071 characters. 8,192-token BPE vocabulary. no pretrained weights; just pytorch and a short pipeline.

current state:

| | |
|---|---:|
| corpus | 26,164,071 chars / 4,936,552 words / 2,298 stories |
| books | 56 (36 collections + 20 novels, english only) |
| expansion vs original 4-book corpus | 19.83x (1,319,666 -> 26,164,071 chars) |
| train / val chars | 23,548,796 / 2,648,427 (89.9 / 10.1) |
| train / val stories | 2,154 / 144 whole stories |
| split | whole-story ~10% per book; contiguous end-of-book chapter suffix near 10% for the 20 novels |
| tokenizer | 8,192-token byte-level BPE (incl. `<|endoftext|>`), 0 OOV |
| train / val tokens | 5,908,314 / 664,695 (0.251 tokens/char, ~4 chars/token) |
| model | 128,987,392 params, 24 layers, 640 dim, 10 heads, 512 context |
| training | 40,000 steps, 8 x 512 = 4,096 tokens/step, 163.84M tokens (~27.7 epochs), AdamW + warmup/cosine |
| checkpoints | `checkpoints_bpe/model.pt` (~1.6 GB resume state), `checkpoints_bpe/best.pt` (~0.5 GB best val) |

## corpus

56 english-language public-domain books from Project Gutenberg: classic fairy/folk collections (Aesop, Jacobs, Grimm Household Tales, Andersen, the 12 Lang coloured fairy books, Celtic, Indian, Punjab, Scottish, Irish, Japanese, Arabian Nights, Mabinogion, Dulac, Perrault, Happy Prince, Beatrix Potter, Junior Classics volumes 1/4/5) plus 20 classic novels (Alice, Through the Looking-Glass, Anne of Green Gables, Black Beauty, Gulliver's Travels, The Jungle Book, The Second Jungle Book, Lilith, Little Women, Peter Pan, Phantastes, The Princess and the Goblin, The Princess and Curdie, Robinson Crusoe, The Secret Garden, Treasure Island, The Water-Babies, The Wind in the Willows, Winnie-the-Pooh, The Wonderful Wizard of Oz).

| group | books | stories | chars | words |
|---|---:|---:|---:|---:|
| collections | 36 | 1,795 | 18,712,032 | 3,545,056 |
| novels | 20 | 503 | 7,450,609 | 1,391,496 |
| **total (story spans)** | **56** | **2,298** | **26,162,641** | **4,936,552** |

the full file is 26,164,071 chars; the extra 1,430 chars are the book-title headers between story spans. per-book stats are in `data/processed/manifest.json` and `data/processed/split_manifest.json`.

<details>
<summary>all 56 books</summary>

| book | stories | chars | words |
|---|---:|---:|---:|
| Aesop's Fables | 284 | 191,627 | 37,282 |
| English Fairy Tales | 43 | 264,513 | 51,131 |
| The Fairy Book | 36 | 654,134 | 120,161 |
| Celtic Fairy Tales | 26 | 310,925 | 60,769 |
| More English Fairy Tales | 49 | 248,888 | 48,677 |
| Household Tales (Grimm) | 211 | 1,469,704 | 283,136 |
| Andersen's Fairy Tales | 126 | 1,989,767 | 370,568 |
| The Blue Fairy Book | 37 | 726,995 | 138,091 |
| The Red Fairy Book | 37 | 647,863 | 124,192 |
| The Green Fairy Book | 42 | 617,825 | 115,703 |
| The Yellow Fairy Book | 48 | 576,015 | 109,855 |
| The Grey Fairy Book | 35 | 509,601 | 96,928 |
| The Violet Fairy Book | 35 | 526,735 | 101,722 |
| The Crimson Fairy Book | 36 | 502,232 | 97,113 |
| The Brown Fairy Book | 32 | 502,758 | 96,598 |
| The Pink Fairy Book | 41 | 505,157 | 97,682 |
| The Orange Fairy Book | 33 | 509,468 | 97,804 |
| The Olive Fairy Book | 28 | 479,164 | 90,599 |
| The Lilac Fairy Book | 33 | 506,372 | 97,786 |
| The Arabian Nights Entertainments | 32 | 589,051 | 110,510 |
| Indian Fairy Tales | 28 | 303,341 | 57,642 |
| Tales of the Punjab | 43 | 370,905 | 68,446 |
| The Scottish Fairy Book | 28 | 339,975 | 64,805 |
| Fairy and Folk Tales of the Irish Peasantry | 64 | 556,638 | 104,214 |
| Irish Fairy Tales (Stephens) | 10 | 350,594 | 66,019 |
| Japanese Fairy Tales (Ozaki) | 21 | 368,700 | 70,083 |
| Japanese Fairy Tales (Grace James) | 38 | 340,995 | 64,475 |
| The Mabinogion | 12 | 553,460 | 104,725 |
| Edmund Dulac's Fairy-Book | 15 | 308,490 | 57,728 |
| Fairy Tales of All Nations | 28 | 429,809 | 77,684 |
| The Tales of Mother Goose | 8 | 90,405 | 16,972 |
| The Happy Prince and Other Tales | 5 | 85,528 | 16,162 |
| The Great Big Treasury of Beatrix Potter | 19 | 155,068 | 27,960 |
| The Junior Classics, Volume 1 | 115 | 689,378 | 131,371 |
| The Junior Classics, Volume 4 | 79 | 706,670 | 133,941 |
| The Junior Classics, Volume 5 | 38 | 733,282 | 136,522 |
| Alice's Adventures in Wonderland | 12 | 142,535 | 26,322 |
| Through the Looking-Glass | 12 | 158,655 | 29,085 |
| Anne of Green Gables | 38 | 558,128 | 102,225 |
| Black Beauty | 49 | 301,667 | 59,685 |
| Gulliver's Travels | 39 | 569,165 | 102,905 |
| The Jungle Book | 7 | 270,803 | 50,762 |
| The Second Jungle Book | 8 | 343,643 | 63,566 |
| Lilith | 47 | 497,946 | 93,436 |
| Little Women | 47 | 1,004,595 | 185,867 |
| Peter Pan | 17 | 254,448 | 47,107 |
| Phantastes | 25 | 369,697 | 68,595 |
| The Princess and Curdie | 35 | 297,907 | 55,836 |
| The Princess and the Goblin | 32 | 272,486 | 50,804 |
| Robinson Crusoe | 20 | 620,344 | 120,800 |
| The Secret Garden | 27 | 427,431 | 80,465 |
| Treasure Island | 34 | 359,918 | 67,867 |
| The Water-Babies | 8 | 351,940 | 66,495 |
| The Wind in the Willows | 12 | 323,700 | 58,343 |
| Winnie-the-Pooh | 10 | 120,222 | 22,059 |
| The Wonderful Wizard of Oz | 24 | 205,379 | 39,272 |

</details>

cleaning is not gentle. per book: strip gutenberg boilerplate and book-specific front/back matter, reflow hard-wrapped paragraphs, normalize typography (curly quotes -> ascii, dashes, ligatures/accents, emphasis markers, html, footnote brackets), remove illustration captions, decorative separators, standalone page numbers, footnote paragraphs, transcriber notes, dropped editorial section labels and inline source/credit lines, then collapse spaces and blank lines. story boundaries come from TOC-aware heading detection and per-book anchors; the final combined file is clean english prose.

`split_data.py` never cuts a story or word:

- collections: deterministic (seed 42) shuffled selection of whole stories per book until ~10% of that book's characters; 85 validation stories across the 36 collections.
- the 20 novels: a contiguous suffix of whole chapters nearest ~10% of the book, so validation is a coherent held-out ending rather than scattered chapters; 59 validation chapters across the 20 novels. contiguous chapter boundaries are coarse, so a few books land around 16-17%; never a cut inside a chapter.
- every story is written as its own document separated by `<|endoftext|>` (`\n\n<|endoftext|>\n\n`) so the model learns where stories end and generation can stop on EOS.

## tokenizer

byte-level BPE trained only on `data/processed/train.txt` with HuggingFace `tokenizers`:

| | |
|---|---:|
| vocab size | 8,192 (id 0 = `<|endoftext|>`) |
| train tokens | 5,908,314 |
| val tokens | 664,695 |
| tokens / char | 0.251 (~4 chars/token) |
| round-trip | exact on train and val |
| files | `tokenizer/tokenizer.json` (BPE backend) + `tokenizer/vocab_bpe.json` (metadata) |

the EOS marker is handled explicitly as a special token during encode/decode, never learned as a merge. byte-level BPE has zero OOV tokens for arbitrary UTF-8. the legacy 79-token character tokenizer remains at `tokenizer/vocab.json` for inference with old char-level checkpoints; new training defaults to `TOKENIZER_FILE="tokenizer/vocab_bpe.json"`.

## config

model:

| knob | value |
|---|---:|
| `VOCAB_SIZE` | 8,192 |
| `BLOCK_SIZE` | 512 |
| `N_EMBD` | 640 |
| `N_HEAD` | 10 (head dim 64) |
| `N_LAYER` | 24 |
| `DROPOUT` | 0.25 |
| params | 128,987,392 |

optimization:

| knob | value |
|---|---:|
| optimizer | AdamW (fused on cuda) |
| betas | (0.9, 0.95) |
| lr | 5e-4 -> 5e-5 cosine |
| warmup | 800 steps |
| weight decay | 0.2, weight matrices only (no decay on biases/LayerNorm) |
| grad clip | 1.0 |
| label smoothing | 0.05 on training loss only (eval loss unsmoothed) |
| batch / tokens per step | 8 x 512 = 4,096 (4 per GPU on 2x T4) |
| max steps | 40,000 |
| total token passes | 163.84M (~27.7 epochs over 5.9M train tokens) |
| eval | every 250 steps, 32 fixed evenly-spaced windows per split |
| checkpoints | every 1000 steps + `best.pt` on every val improvement |
| early stop | disabled by default so the full 40k schedule runs (`EARLY_STOP_PATIENCE=0`) |
| amp | fp16 + GradScaler on T4, native bf16 on Ampere+ (compute capability >= 8) |
| compile | `torch.compile` default mode on cuda, fixed static shape, warmup with eager fallback |
| DDP | gradient all-reduce compressed to fp16 on T4 / bf16 on Ampere+ |

generation defaults:

| knob | value |
|---|---:|
| `GENERATE_MAX_TOKENS` | 600 |
| `TEMPERATURE` | 0.8 |
| `TOP_K` | 40 |
| `TOP_P` | 0.95 |
| `REPETITION_PENALTY` | 1.1 |
| `SEED` | 42 |

where the params live:

| piece | params | share |
|---|---:|---:|
| `word_pot` token embedding (8,192 x 640) | 5,242,880 | 4.06% |
| `spot_pot` position embedding (512 x 640) | 327,680 | 0.25% |
| 24 x `MagicBlock` | 118,164,480 | 91.61% |
| `final_soup` LayerNorm | 1,280 | 0.001% |
| `head` output projection (640 -> 8,192) | 5,251,072 | 4.07% |
| **total** | **128,987,392** | **100%** |

no weight tying: embeddings + head are ~10.5M params (8.1%); the old char model could ignore tying because the head was tiny, but with an 8,192-token vocab the output head matters.

## model

`TaleWizard` (aliased `GPT`) is a standard pre-LN decoder:

```
ids -> word_pot[ids] + spot_pot[0..t-1] -> dropout
    -> 24 x MagicBlock (causal attention + 4x GELU MLP, pre-LN, residual)
    -> final_soup LayerNorm -> head -> logits over 8,192 BPE tokens
```

attention keeps the `nn.MultiheadAttention` parameter layout (`attn.in_proj_weight`, `attn.in_proj_bias`, `attn.out_proj`) so checkpoints stay conventional, but the forward pass pulls those weights directly into `F.scaled_dot_product_attention(..., is_causal=True)`. on cuda T4 this reaches the memory-efficient/fused SDPA path instead of materializing a 512x512 mask 24 times per step.

init is GPT-2 style: normal(0, 0.02) for embeddings/linears/projections, zeros for biases, LayerNorm at (1, 0), and residual output projections (`attn.out_proj`, `mlp.2`) scaled to `0.02 / sqrt(2 * 24) = 0.002887`. initial cross-entropy is ~ln(8192) ~= 9.01.

positions are a learned absolute table (`spot_pot`, 512 x 640). training crops are random 512-token windows, so position 0 means "first slot of this crop", not "start of a story". generation uses a KV cache layer-by-layer; when the cache reaches the 512-token context it re-anchors on the recent half of the generated text, so stories can run past 512 tokens without recomputing everything.

## training

40,000 steps x 4,096 tokens = 163.84M token passes. the 5.9M-token train split means ~27.7 epochs, ~126.8 PFLOPs of nominal compute (`6ND`). that is less total compute than the old 101M-char model's 149 PFLOPs (245.8M tokens) while giving the model far more unique text and a much bigger tokenizer.

speed and memory path:

- **token cache**: `train.py` builds `data/processed/train.bin` / `val.bin` (uint16) once from the tokenizer and split hashes, validates EOS counts + exact decode round-trip, then memmaps them. on cuda the whole train/val streams (5.9M / 0.66M tokens <= 20M limit) are copied once into a GPU-resident long tensor so batches are one indexing op with zero host transfer per step. larger corpora fall back to pinned host memory (override `GPU_DATA_TOKENS`).
- **fixed shapes**: training and eval both run at `LOCAL_BATCH_SIZE x 512`, so `torch.compile(mode=default, dynamic=False)` specializes one graph. compile wraps the DDP model so TorchDynamo's built-in DDPOptimizer splits backward at bucket boundaries and overlaps all-reduce with backward compute. a one-time no-sync warmup runs forward+backward (weights/optimizer untouched, grads discarded) and falls back to eager on all ranks if any rank fails.
- **DDP**: 2x T4 uses `torch.distributed.run`, usually `--nproc_per_node=2`, splitting the global batch (4 per GPU) and averaging gradients. `fp16_compress_hook` is used on T4 and `bf16_compress_hook` on native Ampere+ so gradient communication matches the AMP dtype.
- **fused optimizer**: AdamW uses `fused=True` on CUDA; `zero_grad(set_to_none=True)` frees gradient buffers; grad clipping and stats avoid extra host syncs.
- **eval**: 32 fixed evenly-spaced windows per split, sharded across DDP ranks in static chunks with padded rows masked out of the loss and one all-reduce per split. eval runs at step 0 before training, which also warms the eval graph.
- **atomic checkpoints**: written to `.tmp` then `os.replace`d. `best.pt` is saved whenever val improves; `model.pt` carries model + optimizer + scaler + step + best_val + best_step. an interrupted run saves a resume checkpoint in `finally`. resume checkpoints are written every 1000 steps to cut synchronous multi-GB disk writes (only a few minutes of progress at risk).

correctness / resume guarantees:

- `train.py` refuses to start on missing split/tokenizer, vocab size mismatch, wrong BPE EOS handling, EOS count mismatch, or encode/decode round-trip mismatch.
- checkpoints record architecture shape + tokenizer identity (`kind`, `vocab_size`, `eos_token`, `eos_id`, sha256 of vocab metadata + backend tokenizer file); resume checkpoints also record train/val hashes. resume fails loudly on any architecture or tokenizer mismatch; use a fresh `CHECKPOINT_DIR` instead.
- resume restores weights, optimizer, scaler, step and best val/step. optimizer state is kept while current weight decay/betas are applied, and lr is recomputed from the current step and `MAX_STEPS`. dropout, label smoothing, lr, wd and steps can be changed for a new stage without a shape mismatch.
- legacy weight-only or char-tokenizer checkpoints are rejected by `train.py` for safety; `generate.py` still loads them for inference.
- RNG state is not saved, so a resumed run is not bit-identical to an uninterrupted one. cross-rank/GPU nondeterminism also applies; val windows and seeds are deterministic.
- `model.pt` is written at step 0 too, so a crash after the initial best checkpoint still resumes cleanly. a directory with `best.pt` but no `model.pt` raises instead of silently overwriting it.

observed run (2x T4, seed 42): val loss bottomed out at 3.6017 at step 8,500, then climbed to 4.0669 by step 40,000 while train loss fell to 0.8312. `best.pt` stays on the step-8,500 checkpoint and `generate.py` picks it automatically. the 129M model is overfitting the 26M-char corpus; more data is the next thing to try.

runtime overrides (env vars): `MAX_STEPS`, `EVAL_INTERVAL`, `EVAL_ITERS`, `SAVE_INTERVAL`, `LOG_INTERVAL`, `BATCH_SIZE`, `BLOCK_SIZE`, `EARLY_STOP_PATIENCE`, `LABEL_SMOOTHING`, `CHECKPOINT_DIR`, `TOKENIZER_FILE`, `TORCH_COMPILE=0`, `TORCH_COMPILE_MODE`, `DDP_COMPRESS=0`, `GPU_DATA_TOKENS`, `START_STEP` (advance step pointer using checkpoint weights/optimizer; requires an existing resume checkpoint).

## generation

`generate.py` prefers `best.pt`, then `model.pt`, defaulting to `checkpoints_bpe/` and falling back to legacy `checkpoints/` when no `CHECKPOINT_DIR` override is set.

```bash
python3 generate.py
python3 generate.py "Once upon a time" 600 0.8 40 0.95 1.1 42
```

positional args (all optional): `prompt`, `max_new_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`. `-h` / `--help` prints the usage and defaults without loading a checkpoint. `temperature=0` selects greedy decoding. BPE and legacy char checkpoints are both supported: architecture is read from checkpoint `config`, and the matching tokenizer is located/validated by metadata (or inferred by vocab size for old weight-only checkpoints).

sampling uses temperature, top-k, top-p, repetition penalty and a KV cache. token ids that would decode to invalid/control text (stray byte fragments, replacement chars, control codes) are masked out of sampling so output stays clean UTF-8. generation stops on `<|endoftext|>` or after `max_new_tokens`, then trims back to the last complete sentence at a real sentence boundary with balanced quotes (with abbreviation/initial handling); if no sentence boundary exists it falls back to a whole-word cut plus `...`, never mid-word. the prompt is always preserved.

## files

| file | job |
|---|---|
| `prepare_data.py` | clean 56 raw Gutenberg books, reflow paragraphs, normalize typography, segment into stories, write `combined.txt` + `manifest.json` |
| `split_data.py` | story-aware 90/10 split (EOS-separated docs; whole stories for collections, contiguous chapter suffix for novels) -> `train.txt` / `val.txt` / `split_manifest.json` |
| `tokenizer/tokenizer.py` | unified BPE + legacy char tokenizer: encode/decode, explicit EOS handling, save/load |
| `tokenizer/train_tokenizer.py` | train byte-level BPE on train split only -> `tokenizer/tokenizer.json` + `tokenizer/vocab_bpe.json`, with round-trip/EOS checks |
| `model/transformer.py` | `MagicBlock`, `TaleWizard` / `GPT`, causal SDPA, KV-cache generation, top-k/top-p/penalty sampler, blocked-id mask |
| `train.py` | uint16 token cache, GPU-resident data, AMP, `torch.compile`, DDP + dtype-matched grad compression, sharded eval, atomic checkpoints, metadata checks, resume, early stop |
| `generate.py` | load BPE or legacy char checkpoint, sample, block invalid tokens, clean EOS/sentence trim |
| `config.py` | all hyperparameters above |
| `tests/` | unit checks for generation cleanup |
| `requirements.txt` | `torch>=2.1`, `tokenizers>=0.15`, `numpy>=1.24` |

## run it

the processed corpus, split and BPE tokenizer are committed, so a fresh training run is one command from the repo root:

```bash
python3 train.py
python3 generate.py "Once upon a time"
```

on two T4s (Kaggle), use both GPUs with DDP; the global batch stays 8 (4 per GPU), so the math and checkpoints match single-GPU:

```bash
python3 -m torch.distributed.run --standalone --nproc_per_node=2 train.py
```

the token cache rebuilds automatically if missing or stale (it is gitignored). resume is automatic from `checkpoints_bpe/model.pt` when present; to extend a run change `MAX_STEPS`, for a new stage use a fresh `CHECKPOINT_DIR`. early stopping is off by default so the full 40k schedule runs; set `EARLY_STOP_PATIENCE=2500` to re-enable it.

full rebuild from raw books (only needed if you change cleaning/splitting/tokenizer):

```bash
python3 prepare_data.py
python3 split_data.py
python3 tokenizer/train_tokenizer.py
python3 train.py
```

to test a quick tiny model on CPU without touching the production config:

```bash
MAX_STEPS=2 EVAL_INTERVAL=1 EVAL_ITERS=2 SAVE_INTERVAL=2 BATCH_SIZE=2 BLOCK_SIZE=64 \
TORCH_COMPILE=0 CHECKPOINT_DIR=/tmp/tinytale_smoke python3 - <<'PY'
import runpy, config
config.N_EMBD, config.N_HEAD, config.N_LAYER, config.DROPOUT = 64, 4, 2, 0.0
config.WARMUP_STEPS = 2
runpy.run_path("train.py", run_name="__main__")
PY
CHECKPOINT_DIR=/tmp/tinytale_smoke python3 generate.py "Once upon a time" 40
```

run the unit tests (stdlib `unittest`, no extra install):

```bash
python3 -m unittest
```
