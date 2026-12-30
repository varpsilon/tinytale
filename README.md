# TinyTale

a ~101M-parameter character-level GPT trained from scratch on english fairy tales. seven public-domain books, 502 stories, 2,440,794 characters. 79-token character vocab. no pretrained weights, no tokenizer library, no trainer abstraction. just pytorch and a short pipeline.

current state:

| | |
|---|---:|
| corpus | 2,440,794 chars / 463,511 words / 502 stories |
| books | 7 (english only) |
| expansion vs original 4-book corpus | 1.85x (1,319,666 -> 2,440,794 chars) |
| train / val chars | 2,197,229 / 243,708 (90.0 / 10.0) |
| val split | 24 whole stories, balanced per book |
| tokenizer | 79 tokens, zero OOV on train + val |
| model | 101,089,359 params, 32 layers, 512 dim, 8 heads, 256 context |
| training | 30,000 steps, 8,192 tokens/step, AdamW + warmup/cosine, AMP on cuda |
| checkpoints | `checkpoints/model.pt` (~1.2 GB resume state), `checkpoints/best.pt` (~386 MB best val) |

## corpus

all seven are english-language collections. grimm / andersen are english translations; celtic is jacobs' english retelling of irish, scottish and welsh tales. japanese fairy tales and arabian nights were in a previous draft and got cut.

| book | stories | chars | words |
|---|---:|---:|---:|
| Grimm's Fairy Tales | 51 | 467,356 | 89,307 |
| Andersen's Fairy Tales | 18 | 298,294 | 55,330 |
| Aesop's Fables | 284 | 195,893 | 38,024 |
| English Fairy Tales (Joseph Jacobs) | 43 | 264,553 | 51,138 |
| The Fairy Book (Dinah Maria Mulock) | 36 | 654,526 | 120,227 |
| Celtic Fairy Tales (Joseph Jacobs) | 26 | 310,925 | 60,769 |
| More English Fairy Tales (Joseph Jacobs) | 44 | 249,090 | 48,716 |
| **total** | **502** | **2,440,794** | **463,511** |

cleaning is not gentle. per book: cut at the gutenberg start/end markers, cut front matter at a book-specific start anchor, cut back matter/notes/illustrations at an end anchor, drop illustration captions, decorative separators, standalone page numbers and footnote paragraphs, then normalize typography (curly quotes -> ascii, dashes -> hyphen, ligatures/accents -> ascii, strip `_` / `*` emphasis, html tags and footnote brackets), collapse spaces and blank lines, and segment stories at detected headings or TOC titles. the final combined file is ascii except for two `£` signs. no TOC, illustration, footnote, transcriber-note or html leaks left in it.

the split is by whole story, not by slicing at 90% of the string. `data/processed/manifest.json` stores every story's title and char offsets; `split_data.py` picks whole stories per book with seed 42 until it lands near 10% of that book's chars. result: 24 validation stories, no story or word cut in half. val/train overlap is about 2.9% of val 5-grams, mostly stock fairy-tale phrasing.

## config

model:

| knob | value |
|---|---:|
| `VOCAB_SIZE` | 79 |
| `BLOCK_SIZE` | 256 |
| `N_EMBD` | 512 |
| `N_HEAD` | 8 (head dim 64) |
| `N_LAYER` | 32 |
| `DROPOUT` | 0.1 |
| params | 101,089,359 |

optimization:

| knob | value |
|---|---:|
| optimizer | AdamW (fused on cuda) |
| betas | (0.9, 0.95) |
| lr | 3e-4 -> 3e-5 cosine |
| warmup | 300 steps |
| weight decay | 0.1, weight matrices only (no decay on biases/LayerNorm) |
| grad clip | 1.0 |
| batch / tokens per step | 32 x 256 = 8,192 |
| max steps | 30,000 |
| eval | every 500 steps, 20 fixed evenly-spaced windows per split |
| checkpoints | every 1,000 steps + `best.pt` on every val improvement |

where the params live:

| piece | params | share |
|---|---:|---:|
| `word_pot` token embedding (79 x 512) | 40,448 | 0.04% |
| `spot_pot` position embedding (256 x 512) | 131,072 | 0.13% |
| 32 x `MagicBlock` | 100,876,288 | 99.79% |
| `final_soup` LayerNorm | 1,024 | 0.001% |
| `head` output projection (512 -> 79) | 40,527 | 0.04% |
| **total** | **101,089,359** | **100%** |

roughly 2/3 of each block is the 512 -> 2048 -> 512 GELU MLP, 1/3 is attention, and the LayerNorms are a rounding error. no weight tying — the embedding and head together are ~81k params, so tying them would save 0.04% and buy nothing.

## model

`TaleWizard` (aliased `GPT`) is a standard pre-LN decoder:

```
ids -> word_pot[ids] + spot_pot[0..t-1] -> dropout
    -> 32 x MagicBlock (causal attention + 4x GELU MLP, pre-LN, residual)
    -> final_soup LayerNorm -> head -> logits over 79 chars
```

attention keeps the `nn.MultiheadAttention` parameter layout (`attn.in_proj_weight`, `attn.in_proj_bias`, `attn.out_proj`) so checkpoints stay conventional, but the forward pass pulls those weights directly into `F.scaled_dot_product_attention(..., is_causal=True)`. on cuda that reaches the fused causal sdpa / flash-attention path instead of allocating a 256x256 mask 32 times per step. verified against the old masked path to ~5e-7 max diff.

init is GPT-2 style: normal(0, 0.02) for embeddings/linears/projections, zeros for biases, LayerNorm left at (1, 0), and residual output projections (`attn.out_proj`, `mlp.2`) scaled to `0.02 / sqrt(2 * 32) = 0.0025`. with 32 layers the default pytorch residual init gets noisy; this one starts at ln(79) ~= 4.37 cross-entropy instead of ~4.53.

positions are a learned absolute table (`spot_pot`, 256 x 512). training crops are random 256-char windows, so position 0 means "first slot of this crop", not "start of a story". generation keeps the last 256 tokens and re-indexes them 0..255 every step. no RoPE, no ALiBi, no KV cache.

## training

30,000 steps x 8,192 tokens = 245.76M token passes. the training split is 2,197,229 chars, so that is about 112 epochs over a 2.2M-char corpus, ~149 PFLOPs of nominal compute (`6ND`).

yes, 112 epochs for a 101M model is not Chinchilla. it will memorize. validation loss will likely bottom out well before step 30,000. that is why `best.pt` exists: every eval checks fixed windows, saves model weights + config whenever val improves, and `generate.py` prefers `best.pt` over the final/resumed model. `model.pt` carries model + optimizer + scaler + step + best_val for exact resume of the run.

details worth knowing:

- AMP on cuda: bf16 if `torch.cuda.is_bf16_supported()` (L4/A100), else fp16 with GradScaler (T4). CPU runs fp32 with AMP off.
- eval uses 20 fixed, evenly spaced windows per split (not random batches), so val numbers are comparable across steps and resumes.
- checkpoints are written to a `.tmp` file then `os.replace`d. an interrupted run saves a resume checkpoint in `finally`.
- resume restores weights, optimizer, scaler, step and `best_val`. it does not save RNG state, so a resumed run is not bit-identical to an uninterrupted one. lr at a resumed step is recomputed from the current step and current `MAX_STEPS`.
- `train.py` refuses to start if tokenizer vocab size != `config.VOCAB_SIZE` or if encode/decode doesn't round-trip train/val. it prints a preflight line with vocab, params, chars, amp mode, batch/block, steps, lr/warmup/wd.
- generate reads architecture from the checkpoint's saved `config` and checks tokenizer vocab size against it; legacy weight-only checkpoints still fall back to tensor inference. sampler: temperature 0.8, top-k 40 by default, no repetition penalty, no KV cache.

## files

| file | job |
|---|---|
| `prepare_data.py` | clean 7 raw books, segment into stories, write `combined.txt` + `manifest.json` |
| `split_data.py` | story-aware 90/10 per-book split from the manifest -> `train.txt` / `val.txt` |
| `tokenizer/tokenizer.py` | char tokenizer, encode/decode, save/load |
| `tokenizer/train_tokenizer.py` | builds `tokenizer/vocab.json` from full cleaned corpus; prints round-trip checks |
| `model/transformer.py` | `MagicBlock`, `TaleWizard` / `GPT`, causal SDPA attention, init, generation loop |
| `train.py` | training loop, AMP, schedule, eval, atomic checkpoints, best model, resume |
| `generate.py` | prompt -> temperature + top-k sample; prefers `best.pt` |
| `config.py` | all hyperparameters above |
| `requirements.txt` | `torch>=2.1` (kaggle already has torch) |

## run it

the processed corpus, split and vocab are committed, so a fresh training run is one command from the repo root:

```bash
python3 train.py
python3 generate.py "Once upon a time" 500 0.8 40
```

full rebuild from raw books (only needed if you change cleaning/splitting/tokenizer):

```bash
python3 prepare_data.py
python3 split_data.py
python3 tokenizer/train_tokenizer.py
python3 train.py
```

`generate.py` args: `prompt`, `max_new_tokens` (default 500), `temperature` (0.8), `top_k` (40).

## kaggle

run from the project root so relative paths (`data/processed/...`, `tokenizer/vocab.json`, `checkpoints/`) resolve.

- kaggle's free gpu is currently T4 x2 (P100 retired sept 2026). `train.py` runs on one GPU (`cuda:0`); the second T4 is unused. T4 gets fp16 + GradScaler; L4/A100 get bf16.
- 30k steps on a single T4: roughly 2.5-4 hours (plan on ~3-4h). L4 if selectable: ~1.5-2.5h. A100 if selectable: ~45-90m. shared gpu variance is real; after 50 steps check `elapsed_seconds * (30000 / step) / 3600`.
- fits comfortably in kaggle's 12h session and ~30h weekly quota. checkpoints are ~1.6 GB total (`model.pt` ~1.2 GB + `best.pt` ~386 MB), under the 20 GB `/kaggle/working` limit.
- re-running `train.py` resumes from `checkpoints/model.pt` (model, optimizer, scaler, step, best val). safe to rerun after a timeout.
- runtime overrides via env: `MAX_STEPS`, `EVAL_INTERVAL`, `EVAL_ITERS`, `SAVE_INTERVAL`, `LOG_INTERVAL`, `BATCH_SIZE`, `BLOCK_SIZE`, `CHECKPOINT_DIR`. e.g. `MAX_STEPS=8000 SAVE_INTERVAL=500 python3 train.py`, then raise `MAX_STEPS` and rerun to continue.

## loose ends

- `ttale_project.zip` is an old snapshot from the 57M-param / 93-token / 50k-step version. ignore it.
- `<unk>` is id 0 and decodes literally as the string `<unk>`. train and val have zero OOV, so it never appears in training text, but a sampled id 0 would print `<unk>`.
- training does not save RNG state (see resume note above).
- generation recomputes the full context every character because there is no KV cache. fine for a 500-char sample, silly as a throughput benchmark.
- the model is 101M params trained on 2.2M characters. treat it as a memorizer with good manners, not a scaling-law success story.
