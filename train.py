"""
TinyTale training script.

- ~129M-parameter GPT with byte-level BPE (8192 tokens) or legacy char data.
- Pre-tokenized uint16 binary cache + memmap, copied to GPU once when it fits;
  batches are sliced directly from the active token store with a pinned-memory
  fallback for oversized datasets.
- AMP on CUDA (native bf16 on Ampere+, fp16 + GradScaler otherwise).
- Runs on one GPU by default, or both GPUs with:
    python3 -m torch.distributed.run --standalone --nproc_per_node=2 train.py
  (DDP splits each batch across GPUs; same effective batch and math.)
- Fixed, evenly spaced evaluation windows evaluated in static-size chunks,
  sharded across DDP ranks with one all-reduce.
- Atomic checkpoints, separate best-by-val checkpoint, full resume state,
  fail-loud checkpoint/tokenizer compatibility checks, and early stopping.
"""

from pathlib import Path
import contextlib
import gzip
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import config
from model.transformer import GPT
from tokenizer import Tokenizer

PROCESSED_DIR = Path("data/processed")
TRAIN_FILE = PROCESSED_DIR / "train.txt"
VAL_FILE = PROCESSED_DIR / "val.txt"
TRAIN_GZ = PROCESSED_DIR / "train.txt.gz"
VAL_GZ = PROCESSED_DIR / "val.txt.gz"
TRAIN_BIN = PROCESSED_DIR / "train.bin"
VAL_BIN = PROCESSED_DIR / "val.bin"
CACHE_META = PROCESSED_DIR / "token_cache.json"
VOCAB_FILE = Path(os.environ.get("TOKENIZER_FILE", config.TOKENIZER_FILE))
CHECKPOINT_DIR = Path(os.environ.get("CHECKPOINT_DIR", config.CHECKPOINT_DIR))
CHECKPOINT = CHECKPOINT_DIR / "model.pt"
BEST_CHECKPOINT = CHECKPOINT_DIR / "best.pt"

# Runtime overrides (handy for quick smoke tests or Kaggle time budgets).
MAX_STEPS = max(0, int(os.environ.get("MAX_STEPS", config.MAX_STEPS)))
EVAL_INTERVAL = max(1, int(os.environ.get("EVAL_INTERVAL", config.EVAL_INTERVAL)))
EVAL_ITERS = max(1, int(os.environ.get("EVAL_ITERS", config.EVAL_ITERS)))
SAVE_INTERVAL = max(1, int(os.environ.get("SAVE_INTERVAL", config.SAVE_INTERVAL)))
LOG_INTERVAL = max(1, int(os.environ.get("LOG_INTERVAL", 50)))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", config.BATCH_SIZE))
BLOCK_SIZE = int(os.environ.get("BLOCK_SIZE", config.BLOCK_SIZE))
if BATCH_SIZE <= 0 or BLOCK_SIZE <= 0:
    raise ValueError("BATCH_SIZE and BLOCK_SIZE must be positive.")
EARLY_STOP_PATIENCE = int(
    os.environ.get("EARLY_STOP_PATIENCE", config.EARLY_STOP_PATIENCE)
)
LABEL_SMOOTHING = float(
    os.environ.get("LABEL_SMOOTHING", getattr(config, "LABEL_SMOOTHING", 0.0))
)
if not 0.0 <= LABEL_SMOOTHING < 1.0:
    raise ValueError("LABEL_SMOOTHING must be in [0, 1).")

# Keep fixed-size training/eval graphs memory-safe on T4; the 5x expanded
# ~33M-token train split fits this limit for zero-host-transfer batches, while
# still falling back to pinned host storage on smaller GPUs via env override.
GPU_DATA_TOKEN_LIMIT = int(os.environ.get("GPU_DATA_TOKENS", "50000000"))


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---- device / distributed / mixed precision setup -----------------------
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
RANK = int(os.environ.get("RANK", "0"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_MAIN = RANK == 0
USE_CUDA = torch.cuda.is_available()

if USE_CUDA:
    torch.cuda.set_device(LOCAL_RANK)
    device = f"cuda:{LOCAL_RANK}"
else:
    device = "cpu"

if WORLD_SIZE > 1:
    pg_kwargs = {
        "backend": "nccl" if USE_CUDA else "gloo",
        "rank": RANK,
        "world_size": WORLD_SIZE,
    }
    if USE_CUDA:
        pg_kwargs["device_id"] = torch.device(device)
    dist.init_process_group(**pg_kwargs)

if BATCH_SIZE % WORLD_SIZE != 0:
    raise ValueError(
        f"BATCH_SIZE ({BATCH_SIZE}) must be divisible by WORLD_SIZE ({WORLD_SIZE})."
    )
LOCAL_BATCH_SIZE = BATCH_SIZE // WORLD_SIZE


def env_flag(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


COMPILE_REQUESTED = env_flag("TORCH_COMPILE", USE_CUDA)
COMPILE_MODE = os.environ.get("TORCH_COMPILE_MODE", "default")
COMPRESS_GRADIENTS = env_flag(
    "DDP_COMPRESS", WORLD_SIZE > 1 and USE_CUDA
)

set_seed(config.SEED)

use_amp = USE_CUDA
amp_dtype = torch.float16
if use_amp:
    # torch.cuda.is_bf16_supported() returns True on T4 since torch 2.3
    # (software emulation), which is far slower than fp16 tensor cores.
    # Only use bf16 when the GPU natively supports it (compute capability >= 8).
    try:
        native_bf16 = (
            torch.cuda.is_bf16_supported()
            and torch.cuda.get_device_capability()[0] >= 8
        )
    except Exception:
        native_bf16 = False
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    torch.backends.cudnn.benchmark = True  # fixed shapes on CUDA
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    torch.set_float32_matmul_precision("high")

# bf16 needs no loss scaler; fp16 does.
needs_scaler = use_amp and amp_dtype == torch.float16


def make_grad_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=needs_scaler)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=needs_scaler)


scaler = make_grad_scaler()


def autocast_context():
    return torch.autocast(
        device_type="cuda" if USE_CUDA else "cpu",
        dtype=amp_dtype,
        enabled=use_amp,
    )


def torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def atomic_torch_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(text, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---- tokenizer / pre-tokenized binary cache ------------------------------
def resolve_text_path(plain, compressed):
    if plain.exists():
        return plain
    if compressed.exists():
        return compressed
    return plain


def read_text_file(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.read()
    return path.read_text(encoding="utf-8")


TRAIN_INPUT = resolve_text_path(TRAIN_FILE, TRAIN_GZ)
VAL_INPUT = resolve_text_path(VAL_FILE, VAL_GZ)
if not TRAIN_INPUT.exists() or not VAL_INPUT.exists():
    raise FileNotFoundError(
        "Missing train/val split (train.txt[.gz], val.txt[.gz]). "
        "Run prepare_corpus.py and split_data.py first."
    )
if not VOCAB_FILE.exists():
    raise FileNotFoundError(
        f"Tokenizer file not found: {VOCAB_FILE}. "
        "Run tokenizer/train_tokenizer.py first."
    )

tok = Tokenizer.load(VOCAB_FILE)
if len(tok) != config.VOCAB_SIZE:
    raise ValueError(
        f"Vocab size mismatch: tokenizer has {len(tok)}, config expects "
        f"{config.VOCAB_SIZE}. Re-run tokenizer/train_tokenizer.py and update config.py."
    )
if tok.kind == "bpe":
    if tok.eos_id is None or not tok.eos_token:
        raise ValueError("BPE tokenizer has no EOS token configured.")
    if tok.encode(tok.eos_token) != [tok.eos_id]:
        raise ValueError("BPE tokenizer does not isolate its EOS token.")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenizer_signature(vocab_file):
    h = hashlib.sha256()
    raw = vocab_file.read_bytes()
    h.update(raw)
    try:
        meta = json.loads(raw.decode("utf-8"))
    except Exception:
        meta = None
    if isinstance(meta, dict) and meta.get("tokenizer_file"):
        tok_path = Path(meta["tokenizer_file"])
        if not tok_path.is_absolute():
            tok_path = vocab_file.parent / tok_path
        if not tok_path.exists():
            raise FileNotFoundError(
                f"Tokenizer backend file missing: {tok_path}"
            )
        h.update(tok_path.read_bytes())
    return h.hexdigest()


def text_file_sha256(path):
    h = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


TOKENIZER_SHA = tokenizer_signature(VOCAB_FILE)
TRAIN_TEXT_SHA = text_file_sha256(TRAIN_INPUT)
VAL_TEXT_SHA = text_file_sha256(VAL_INPUT)
TOKEN_CACHE_KEY = {
    "version": 1,
    "dtype": "uint16",
    "tokenizer_kind": tok.kind,
    "tokenizer_sha256": TOKENIZER_SHA,
    "train_sha256": TRAIN_TEXT_SHA,
    "val_sha256": VAL_TEXT_SHA,
}


def tokenizer_meta(tok_obj):
    return {
        "kind": tok_obj.kind,
        "vocab_size": len(tok_obj),
        "eos_token": tok_obj.eos_token,
        "eos_id": tok_obj.eos_id,
        "file": str(VOCAB_FILE),
        "sha256": TOKENIZER_SHA,
    }


TOKENIZER_IDENTITY_KEYS = ("kind", "vocab_size", "eos_token", "eos_id", "sha256")


def tokenizer_meta_matches(saved, current):
    if not isinstance(saved, dict):
        return False
    return all(saved.get(key) == current.get(key) for key in TOKENIZER_IDENTITY_KEYS)


def token_cache_valid():
    if not CACHE_META.exists() or not TRAIN_BIN.exists() or not VAL_BIN.exists():
        return False
    try:
        meta = json.loads(CACHE_META.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    for key, value in TOKEN_CACHE_KEY.items():
        if meta.get(key) != value:
            return False
    try:
        train_tokens = int(meta["train_tokens"])
        val_tokens = int(meta["val_tokens"])
    except (KeyError, TypeError, ValueError):
        return False
    return (
        train_tokens > BLOCK_SIZE
        and val_tokens > BLOCK_SIZE
        and TRAIN_BIN.stat().st_size == train_tokens * 2
        and VAL_BIN.stat().st_size == val_tokens * 2
    )


def _encode_split_to_uint16(path, label, text):
    ids = tok.encode(text)
    if not ids:
        raise ValueError(f"Tokenizer produced no tokens for {label}.")
    max_id = max(ids)
    if max_id > 65535:
        raise ValueError(
            f"Token id {max_id} in {label} exceeds uint16 token cache range."
        )
    if tok.kind == "bpe":
        expected_eos = text.count(tok.eos_token)
        actual_eos = ids.count(tok.eos_id)
        if expected_eos != actual_eos:
            raise ValueError(
                f"EOS marker mismatch in {label}: {actual_eos} != {expected_eos}"
            )
        if expected_eos == 0:
            raise ValueError(
                f"{label} has no {tok.eos_token} markers; re-run split_data.py."
            )
    if tok.decode(ids) != text:
        raise ValueError(
            f"Tokenizer round-trip mismatch on {label}; rebuild tokenizer."
        )
    arr = np.asarray(ids, dtype=np.uint16)
    tmp = path.with_name(path.name + ".tmp")
    arr.tofile(str(tmp))
    if tmp.stat().st_size != len(ids) * 2:
        raise IOError(f"Short token cache write for {label}: {tmp}")
    os.replace(tmp, path)
    return int(arr.shape[0])


def build_token_cache():
    train_text = read_text_file(TRAIN_INPUT)
    val_text = read_text_file(VAL_INPUT)
    train_tokens = _encode_split_to_uint16(TRAIN_BIN, "train", train_text)
    val_tokens = _encode_split_to_uint16(VAL_BIN, "val", val_text)
    if train_tokens <= BLOCK_SIZE or val_tokens <= BLOCK_SIZE:
        raise ValueError("Dataset split is too small for the configured BLOCK_SIZE.")
    meta = {
        **TOKEN_CACHE_KEY,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "eos_id": tok.eos_id,
    }
    atomic_write_text(json.dumps(meta, indent=2), CACHE_META)
    return meta


if not token_cache_valid():
    if IS_MAIN:
        print("[data] Building pre-tokenized uint16 binary cache...", flush=True)
    if IS_MAIN:
        cache_info = build_token_cache()
        print(
            f"[data] cached train {cache_info['train_tokens']:,} tokens | "
            f"val {cache_info['val_tokens']:,} tokens",
            flush=True,
        )
    if WORLD_SIZE > 1:
        dist.barrier()
else:
    cache_info = json.loads(CACHE_META.read_text(encoding="utf-8"))

if not token_cache_valid():
    raise RuntimeError("Token cache is missing or inconsistent after build.")


class TokenStore:
    """Token store backed by the uint16 memmap; resident on GPU when small."""

    def __init__(self, path, label):
        self.label = label
        self.path = path
        mm = np.memmap(str(path), dtype=np.uint16, mode="r")
        self.length = int(mm.shape[0])
        ids64 = np.array(mm, dtype=np.int64)
        host = torch.from_numpy(ids64)
        self.on_device = False
        self.tensor = None
        self.cpu_tensor = None
        if device.startswith("cuda") and self.length <= GPU_DATA_TOKEN_LIMIT:
            pinned = torch.empty(
                host.shape, dtype=torch.long, pin_memory=True
            )
            pinned.copy_(host)
            self.tensor = torch.empty_like(host, device=device)
            self.tensor.copy_(pinned, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            del pinned
            self.on_device = True
        elif device.startswith("cuda"):
            self.cpu_tensor = torch.empty(
                host.shape, dtype=torch.long, pin_memory=True
            )
            self.cpu_tensor.copy_(host)
        else:
            self.cpu_tensor = host
        del host, ids64

    @property
    def active_device(self):
        if self.on_device:
            return device
        return self.cpu_tensor.device if self.cpu_tensor is not None else "cpu"


train_data = TokenStore(TRAIN_BIN, "train")
val_data = TokenStore(VAL_BIN, "val")
if train_data.length <= BLOCK_SIZE or val_data.length <= BLOCK_SIZE:
    raise ValueError("Dataset split is too small for the configured BLOCK_SIZE.")


# ---- model / optimizer ---------------------------------------------------
model = GPT(
    config.VOCAB_SIZE,
    BLOCK_SIZE,
    config.N_EMBD,
    config.N_HEAD,
    config.N_LAYER,
    config.DROPOUT,
).to(device)
raw_model = model

# Decoupled weight decay on weight matrices only; biases and LayerNorm stay
# undecayed (standard transformer training practice).
decay_params = [p for p in model.parameters() if p.dim() >= 2]
no_decay_params = [p for p in model.parameters() if p.dim() < 2]
param_groups = [
    {"params": decay_params, "weight_decay": config.WEIGHT_DECAY},
    {"params": no_decay_params, "weight_decay": 0.0},
]
optimizer_fused = False
try:
    # fused AdamW is faster on CUDA; CPU keeps the default path.
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.LEARNING_RATE,
        betas=config.BETAS,
        fused=USE_CUDA,
    )
    optimizer_fused = USE_CUDA
except (TypeError, RuntimeError):
    optimizer = torch.optim.AdamW(
        param_groups, lr=config.LEARNING_RATE, betas=config.BETAS
    )

model_config = {
    "vocab_size": config.VOCAB_SIZE,
    "block_size": BLOCK_SIZE,
    "n_embd": config.N_EMBD,
    "n_head": config.N_HEAD,
    "n_layer": config.N_LAYER,
    "dropout": config.DROPOUT,
}
MODEL_ARCH_KEYS = ("vocab_size", "block_size", "n_embd", "n_head", "n_layer")
model_arch = {key: model_config[key] for key in MODEL_ARCH_KEYS}
tok_meta = tokenizer_meta(tok)


def lr_for_step(step):
    """Linear warmup for `step` < WARMUP_STEPS, then cosine decay to MIN_LR."""
    warmup = config.WARMUP_STEPS
    if warmup > 0 and step < warmup:
        return config.LEARNING_RATE * (step + 1) / warmup
    if MAX_STEPS <= warmup:
        return config.MIN_LR
    progress = (step - warmup) / max(1, MAX_STEPS - warmup)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.MIN_LR + (config.LEARNING_RATE - config.MIN_LR) * cosine


BATCH_OFFSETS = torch.arange(BLOCK_SIZE + 1, device=device)
BATCH_OFFSETS_CPU = torch.arange(BLOCK_SIZE + 1)


def get_batch(data_store):
    high = data_store.length - BLOCK_SIZE
    if high <= 0:
        raise ValueError(f"{data_store.label} token store is too small.")
    if data_store.on_device:
        starts = torch.randint(high, (LOCAL_BATCH_SIZE,), device=device)
        idx = starts.unsqueeze(1) + BATCH_OFFSETS.unsqueeze(0)
        batch = data_store.tensor[idx]
    else:
        starts = torch.randint(high, (LOCAL_BATCH_SIZE,), device="cpu")
        idx = starts.unsqueeze(1) + BATCH_OFFSETS_CPU.unsqueeze(0)
        batch = data_store.cpu_tensor[idx]
        if USE_CUDA:
            batch = batch.to(device, non_blocking=True)
    return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()


def build_eval_chunks(data_store):
    """Deterministic evenly spaced windows as padded static-shape chunks.

    Windows are split across DDP ranks. Each rank keeps the same number of
    chunks (batch size LOCAL_BATCH_SIZE, matching the compiled train shape);
    padded rows are masked out of the loss and globally weighted by count.
    """
    max_start = data_store.length - BLOCK_SIZE - 1
    n = max(1, EVAL_ITERS)
    if n == 1 or max_start <= 0:
        starts = [0] * n
    else:
        starts = [int(round(i * max_start / (n - 1))) for i in range(n)]

    starts_t = torch.tensor(starts, dtype=torch.long)
    idx_cpu = starts_t.unsqueeze(1) + BATCH_OFFSETS_CPU.unsqueeze(0)
    if data_store.on_device:
        idx = idx_cpu.to(device)
        full = data_store.tensor[idx]
    else:
        full = data_store.cpu_tensor[idx_cpu]
        if USE_CUDA:
            full = full.to(device)
    x_all = full[:, :-1].contiguous()
    y_all = full[:, 1:].contiguous()

    per_rank = math.ceil(n / WORLD_SIZE)
    my_start = RANK * per_rank
    my_count = max(0, min(per_rank, n - my_start))
    n_chunks = max(1, math.ceil(per_rank / LOCAL_BATCH_SIZE))
    chunks = []
    for chunk_idx in range(n_chunks):
        lo = chunk_idx * LOCAL_BATCH_SIZE
        valid = max(0, min(LOCAL_BATCH_SIZE, my_count - lo))
        if valid > 0:
            base = my_start + lo
            xc = x_all[base:base + valid]
            yc = y_all[base:base + valid]
        else:
            xc = x_all[:0]
            yc = y_all[:0]
        if valid < LOCAL_BATCH_SIZE:
            pad_n = LOCAL_BATCH_SIZE - valid
            if valid == 0:
                pad_idx = torch.zeros(pad_n, dtype=torch.long, device=x_all.device)
            else:
                pad_idx = torch.zeros(pad_n, dtype=torch.long, device=x_all.device)
            px = x_all[pad_idx]
            py = y_all[pad_idx]
            if valid > 0:
                xc = torch.cat([xc, px], dim=0)
                yc = torch.cat([yc, py], dim=0)
            else:
                xc, yc = px, py
        chunks.append((xc.contiguous(), yc.contiguous(), valid))
    return chunks


eval_chunks = {
    "train": build_eval_chunks(train_data),
    "val": build_eval_chunks(val_data),
}


@torch.no_grad()
def estimate_loss():
    was_training = model.training
    model.eval()
    losses = {}
    for name, chunks in eval_chunks.items():
        loss_sum = torch.zeros((), device=device)
        loss_count = torch.zeros((), device=device)
        for xc, yc, valid in chunks:
            with autocast_context():
                logits = model(xc)
                row_losses = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    yc.reshape(-1),
                    reduction="none",
                ).view(xc.size(0), BLOCK_SIZE).mean(dim=1)
            if valid > 0:
                loss_sum = loss_sum + row_losses[:valid].sum()
                loss_count = loss_count + valid
        stats = torch.stack([loss_sum, loss_count])
        if dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        losses[name] = (stats[0] / stats[1].clamp_min(1.0)).item()
    if was_training:
        model.train()
    return losses


def save_resume(step, best_val, best_step):
    if not IS_MAIN:
        return
    state = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val": best_val,
        "best_step": best_step,
        "config": model_config,
        "tokenizer": tok_meta,
        "data": {
            "train_tokens": int(train_data.length),
            "val_tokens": int(val_data.length),
            "train_sha256": TRAIN_TEXT_SHA,
            "val_sha256": VAL_TEXT_SHA,
        },
    }
    if needs_scaler:
        state["scaler"] = scaler.state_dict()
    atomic_torch_save(state, CHECKPOINT)
    print(f"  saved resume checkpoint at step {step}")


def save_best(step, val_loss):
    if not IS_MAIN:
        return
    state = {
        "model": raw_model.state_dict(),
        "step": step,
        "val_loss": val_loss,
        "config": model_config,
        "tokenizer": tok_meta,
    }
    atomic_torch_save(state, BEST_CHECKPOINT)
    print(f"  new best val {val_loss:.4f} -> saved {BEST_CHECKPOINT}")


# ---- resume --------------------------------------------------------------
start_step = 0
best_val = float("inf")
best_step = 0
last_saved_step = -1

if CHECKPOINT.exists():
    saved = torch_load(CHECKPOINT, device)
    if not isinstance(saved, dict) or "model" not in saved:
        raise ValueError(
            f"Unsupported checkpoint format in {CHECKPOINT}; expected a TinyTale "
            "resume checkpoint with 'model' and metadata. Move it aside or set "
            "CHECKPOINT_DIR to a fresh directory."
        )
    saved_cfg = saved.get("config")
    saved_arch = (
        {key: saved_cfg.get(key) for key in MODEL_ARCH_KEYS}
        if isinstance(saved_cfg, dict)
        else None
    )
    if saved_arch != model_arch:
        raise ValueError(
            f"Checkpoint {CHECKPOINT} architecture does not match current config.\n"
            f"  checkpoint: {saved_arch}\n  current:    {model_arch}\n"
            "Use a fresh CHECKPOINT_DIR or restore the matching config/tokenizer."
        )
    saved_tok = saved.get("tokenizer")
    if not tokenizer_meta_matches(saved_tok, tok_meta):
        raise ValueError(
            f"Checkpoint {CHECKPOINT} tokenizer metadata does not match current "
            f"tokenizer.\n  checkpoint: {saved_tok}\n  current:    {tok_meta}\n"
            "Use a fresh CHECKPOINT_DIR or restore the matching tokenizer."
        )
    try:
        raw_model.load_state_dict(saved["model"])
    except RuntimeError as e:
        raise ValueError(
            f"Checkpoint {CHECKPOINT} weights do not match the model: {e}"
        ) from e
    if "optimizer" not in saved:
        raise ValueError(f"Checkpoint {CHECKPOINT} is missing optimizer state.")
    try:
        optimizer.load_state_dict(saved["optimizer"])
    except (KeyError, ValueError) as e:
        raise ValueError(
            f"Could not restore optimizer from {CHECKPOINT}: {e}"
        ) from e
    # Keep optimizer state but apply the current run's weight decay/betas
    # (param group order matches the decay / no-decay groups above).
    for group, weight_decay in zip(
        optimizer.param_groups, (config.WEIGHT_DECAY, 0.0)
    ):
        group["weight_decay"] = weight_decay
        group["betas"] = config.BETAS
    if needs_scaler:
        if "scaler" not in saved:
            raise ValueError(f"Checkpoint {CHECKPOINT} is missing GradScaler state.")
        try:
            scaler.load_state_dict(saved["scaler"])
        except (KeyError, ValueError) as e:
            raise ValueError(
                f"Could not restore GradScaler from {CHECKPOINT}: {e}"
            ) from e
    start_step = int(saved.get("step", 0))
    best_val = float(saved.get("best_val", float("inf")))
    best_step = int(saved.get("best_step", start_step))
    last_saved_step = start_step
    if IS_MAIN:
        print(
            f"Resumed from step {start_step} "
            f"(best val {best_val:.4f} at step {best_step})"
        )
    del saved
elif BEST_CHECKPOINT.exists():
    raise ValueError(
        f"Found {BEST_CHECKPOINT} but no resume checkpoint {CHECKPOINT}. "
        "Move best.pt aside or set CHECKPOINT_DIR to a fresh directory."
    )

start_step_override = os.environ.get("START_STEP")
if start_step_override is not None:
    forced_step = int(start_step_override)
    if forced_step < start_step:
        raise ValueError(
            f"START_STEP ({forced_step}) is behind checkpoint step ({start_step})."
        )
    if forced_step > start_step:
        if start_step == 0 and not CHECKPOINT.exists():
            raise ValueError("START_STEP override requires an existing checkpoint.")
        if IS_MAIN:
            print(
                f"START_STEP override: {start_step} -> {forced_step} "
                f"(using weights/optimizer from step {start_step})"
            )
        start_step = forced_step
        best_step = max(best_step, forced_step)
        last_saved_step = forced_step

compress_name = None
if WORLD_SIZE > 1:
    # Data-parallel across GPUs. Each rank gets its own random stream below;
    # gradients are averaged, matching the single-GPU batch math.
    raw_model.train()
    ddp_kwargs = {"gradient_as_bucket_view": True}
    if USE_CUDA:
        ddp_kwargs["device_ids"] = [LOCAL_RANK]
    try:
        model = torch.nn.parallel.DistributedDataParallel(raw_model, **ddp_kwargs)
    except (TypeError, RuntimeError):
        model = torch.nn.parallel.DistributedDataParallel(
            raw_model, device_ids=([LOCAL_RANK] if USE_CUDA else None)
        )
    if COMPRESS_GRADIENTS:
        try:
            from torch.distributed.algorithms.ddp_comm_hooks import (
                default_hooks as ddp_hooks,
            )

            # Match the all-reduce dtype to the AMP dtype: fp16 on T4,
            # bf16 on native Ampere+ GPUs.
            if amp_dtype == torch.bfloat16:
                hook_names = ("bf16_compress_hook", "fp16_compress_hook")
            else:
                hook_names = ("fp16_compress_hook", "bf16_compress_hook")
            for hook_name in hook_names:
                hook = getattr(ddp_hooks, hook_name, None)
                if hook is None:
                    continue
                try:
                    model.register_comm_hook(None, hook)
                    compress_name = hook_name.split("_")[0]
                    break
                except Exception:
                    continue
        except Exception:
            pass
        if compress_name is None and IS_MAIN:
            print("DDP gradient compression unavailable; using fp32 grads.")
else:
    model = raw_model

# Compile after DDP wrapping so TorchDynamo's DDPOptimizer can split the
# backward graph along DDP bucket boundaries and overlap all-reduce with
# compute. Compiling before DDP fuses backward into one atomic graph, which
# delays every all-reduce until the full backward finishes.
compile_active = False
train_target = model
if COMPILE_REQUESTED:
    if IS_MAIN:
        print(f"Compiling model (mode={COMPILE_MODE}) — one-time warmup...", flush=True)
    local_compile_ok = False
    compiled_model = None
    try:
        compiled_model = torch.compile(train_target, mode=COMPILE_MODE, dynamic=False)
        # Trigger compilation and backward once without DDP gradient sync, then
        # discard grads. Weights/optimizer state stay untouched; RNG is reseeded.
        raw_model.train()
        optimizer.zero_grad(set_to_none=True)
        xw, yw = get_batch(train_data)
        sync_ctx = (
            train_target.no_sync() if WORLD_SIZE > 1 else contextlib.nullcontext()
        )
        with sync_ctx:
            with autocast_context():
                logits_w = compiled_model(xw)
                loss_w = F.cross_entropy(
                    logits_w.view(-1, logits_w.size(-1)),
                    yw.view(-1),
                    label_smoothing=LABEL_SMOOTHING,
                )
            if needs_scaler:
                scaler.scale(loss_w).backward()
            else:
                loss_w.backward()
        optimizer.zero_grad(set_to_none=True)
        local_compile_ok = True
    except Exception as e:
        if IS_MAIN:
            print(
                f"torch.compile failed ({type(e).__name__}: {e}); using eager.",
                flush=True,
            )
        compiled_model = None
        optimizer.zero_grad(set_to_none=True)

    if WORLD_SIZE > 1:
        # Keep ranks in lockstep: if any rank failed to compile, all run eager.
        ok = torch.tensor(
            [1 if local_compile_ok else 0], device=device, dtype=torch.int32
        )
        dist.all_reduce(ok, op=dist.ReduceOp.SUM)
        if int(ok.item()) != WORLD_SIZE:
            if local_compile_ok:
                local_compile_ok = False
                try:
                    torch._dynamo.reset()
                except Exception:
                    pass
            optimizer.zero_grad(set_to_none=True)
            if IS_MAIN:
                print("Compile failed on a rank; all ranks using eager.", flush=True)
    if local_compile_ok:
        model = compiled_model
        compile_active = True
        if IS_MAIN:
            print("Compile warmup OK.", flush=True)
    else:
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        model = train_target
        compile_active = False

# Reset RNG after compile warmup so data/dropout streams are fresh per rank.
set_seed(config.SEED + RANK)

n_params = sum(p.numel() for p in raw_model.parameters())
if USE_CUDA:
    gpu_index = LOCAL_RANK if WORLD_SIZE > 1 else 0
    gpu_name = torch.cuda.get_device_name(gpu_index)
    gpu_cap = torch.cuda.get_device_capability(gpu_index)
    gpu_info = f"{gpu_name} sm{gpu_cap[0]}{gpu_cap[1]}"
else:
    gpu_info = "cpu"
if IS_MAIN:
    print(
        f"config OK | vocab {len(tok)} ({tok.kind}) | params {n_params:,} | "
        f"train tokens {train_data.length:,} ({train_data.active_device}) | "
        f"val tokens {val_data.length:,} | "
        f"steps {start_step}->{MAX_STEPS} | batch {BATCH_SIZE} "
        f"({LOCAL_BATCH_SIZE}/rank) x block {BLOCK_SIZE} = "
        f"{BATCH_SIZE * BLOCK_SIZE:,} tokens/step"
    )
    print(
        f"device: {device} ({gpu_info}) | world: {WORLD_SIZE} | "
        f"optimizer: {'AdamW fused' if optimizer_fused else 'AdamW'} | "
        f"amp: {'on' if use_amp else 'off'}"
        + (f" ({str(amp_dtype).split('.')[-1]})" if use_amp else "")
        + f" | compile: {COMPILE_MODE if compile_active else 'off'}"
        + f" | ddp grad: {compress_name or 'fp32'}"
        + f" | grad clip: {config.GRAD_CLIP} | "
        f"lr {config.LEARNING_RATE:g}->{config.MIN_LR:g} | "
        f"warmup {config.WARMUP_STEPS} | wd {config.WEIGHT_DECAY} | "
        f"dropout {model_config['dropout']} | label smooth {LABEL_SMOOTHING} | "
        f"early stop: {EARLY_STOP_PATIENCE or 'off'}"
    )

if start_step == 0:
    losses = estimate_loss()
    if IS_MAIN:
        print(f"step 0: train {losses['train']:.4f} | val {losses['val']:.4f}")
    if losses["val"] < best_val:
        best_val = losses["val"]
        best_step = 0
        save_best(0, best_val)
    if not CHECKPOINT.exists():
        save_resume(0, best_val, best_step)
        last_saved_step = 0

model.train()
completed_step = start_step
loss_sum = torch.zeros((), device=device)
loss_count = 0
start_time = time.perf_counter()
early_stopped = False

try:
    for step in range(start_step, MAX_STEPS):
        lr = lr_for_step(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data)
        with autocast_context():
            logits = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                label_smoothing=LABEL_SMOOTHING,
            )

        if needs_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            optimizer.step()
        # Free gradient buffers before logging/eval to keep peak memory low.
        optimizer.zero_grad(set_to_none=True)

        completed_step = step + 1
        loss_sum = loss_sum + loss.detach()
        loss_count += 1

        if completed_step % EVAL_INTERVAL == 0 or completed_step == MAX_STEPS:
            losses = estimate_loss()
            improved = losses["val"] < best_val
            if improved:
                best_val = losses["val"]
                best_step = completed_step
                save_best(completed_step, best_val)
            elapsed = time.perf_counter() - start_time
            if IS_MAIN:
                print(
                    f"step {completed_step}: train {losses['train']:.4f} | "
                    f"val {losses['val']:.4f} | best {best_val:.4f} | "
                    f"lr {lr_for_step(completed_step):.2e} | {elapsed:.1f}s"
                )
            if completed_step % SAVE_INTERVAL == 0 or completed_step == MAX_STEPS:
                save_resume(completed_step, best_val, best_step)
                last_saved_step = completed_step
            loss_sum = torch.zeros((), device=device)
            loss_count = 0
            if (
                EARLY_STOP_PATIENCE > 0
                and completed_step < MAX_STEPS
                and completed_step - best_step >= EARLY_STOP_PATIENCE
            ):
                if IS_MAIN:
                    print(
                        f"Early stopping at step {completed_step}: no val "
                        f"improvement for {EARLY_STOP_PATIENCE} steps "
                        f"(best {best_val:.4f} at step {best_step})."
                    )
                early_stopped = True
                break
        elif completed_step % LOG_INTERVAL == 0:
            avg = (loss_sum / max(1, loss_count)).item()
            if IS_MAIN:
                print(
                    f"step {completed_step}: loss {avg:.4f} | lr {lr:.2e} | "
                    f"{time.perf_counter() - start_time:.1f}s"
                )
            loss_sum = torch.zeros((), device=device)
            loss_count = 0
except KeyboardInterrupt:
    if IS_MAIN:
        print("\nInterrupted — saving resume checkpoint...")
finally:
    if completed_step != last_saved_step:
        save_resume(completed_step, best_val, best_step)

if IS_MAIN:
    if early_stopped:
        print("Run stopped early; best checkpoint is up to date.")
    print(f"Resume checkpoint: {CHECKPOINT}")
    print(f"Best checkpoint:   {BEST_CHECKPOINT}")

if dist.is_initialized():
    try:
        dist.barrier()
    except Exception:
        pass
    dist.destroy_process_group()
