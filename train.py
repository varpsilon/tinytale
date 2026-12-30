"""
TinyTale training script.

- Character-level GPT (~101M params) with AdamW + warmup/cosine LR schedule.
- AMP on CUDA (native bf16 on Ampere+, fp16 + GradScaler otherwise).
- Runs on one GPU by default, or both GPUs with:
    python3 -m torch.distributed.run --standalone --nproc_per_node=2 train.py
  (DDP splits each batch across GPUs; same effective batch and math).
- Base data stays on the GPU; eval windows run as one batched forward.
- Fixed, evenly spaced evaluation windows for comparable val loss.
- Atomic checkpoints, separate best-by-val checkpoint, full resume state.
"""

from pathlib import Path
import math
import os
import random
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

import config
from model.transformer import GPT
from tokenizer import Tokenizer

TRAIN_FILE = Path("data/processed/train.txt")
VAL_FILE = Path("data/processed/val.txt")
VOCAB_FILE = Path("tokenizer/vocab.json")
CHECKPOINT_DIR = Path(os.environ.get("CHECKPOINT_DIR", config.CHECKPOINT_DIR))
CHECKPOINT = CHECKPOINT_DIR / "model.pt"
BEST_CHECKPOINT = CHECKPOINT_DIR / "best.pt"

# Runtime overrides (handy for quick smoke tests or Kaggle time budgets).
MAX_STEPS = int(os.environ.get("MAX_STEPS", config.MAX_STEPS))
EVAL_INTERVAL = int(os.environ.get("EVAL_INTERVAL", config.EVAL_INTERVAL))
EVAL_ITERS = int(os.environ.get("EVAL_ITERS", config.EVAL_ITERS))
SAVE_INTERVAL = int(os.environ.get("SAVE_INTERVAL", config.SAVE_INTERVAL))
LOG_INTERVAL = int(os.environ.get("LOG_INTERVAL", 50))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", config.BATCH_SIZE))
BLOCK_SIZE = int(os.environ.get("BLOCK_SIZE", config.BLOCK_SIZE))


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
    dist.init_process_group(
        backend="nccl" if USE_CUDA else "gloo",
        rank=RANK,
        world_size=WORLD_SIZE,
    )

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
COMPRESS_GRADIENTS = env_flag("DDP_COMPRESS", WORLD_SIZE > 1)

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


# ---- data + vocab validation --------------------------------------------
if not TRAIN_FILE.exists() or not VAL_FILE.exists():
    raise FileNotFoundError(
        "Missing train/val split. Run prepare_data.py and split_data.py first."
    )

tok = Tokenizer.load(VOCAB_FILE)
if len(tok) != config.VOCAB_SIZE:
    raise ValueError(
        f"Vocab size mismatch: tokenizer has {len(tok)}, config expects "
        f"{config.VOCAB_SIZE}. Re-run tokenizer/train_tokenizer.py and update config.py."
    )

train_text = TRAIN_FILE.read_text(encoding="utf-8")
val_text = VAL_FILE.read_text(encoding="utf-8")
train_ids = tok.encode(train_text)
val_ids = tok.encode(val_text)

# Round-trip catches any OOV characters (decoded as "<unk>").
if tok.decode(train_ids) != train_text or tok.decode(val_ids) != val_text:
    raise ValueError(
        "Tokenizer produced OOV tokens on train/val data. Rebuild tokenizer/vocab.json."
    )

train_data = torch.tensor(train_ids, dtype=torch.long).to(device)
val_data = torch.tensor(val_ids, dtype=torch.long).to(device)
if len(train_data) <= BLOCK_SIZE or len(val_data) <= BLOCK_SIZE:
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


def get_batch(data):
    # Data lives on the GPU already; gather all windows with one indexing op.
    starts = torch.randint(
        len(data) - BLOCK_SIZE, (LOCAL_BATCH_SIZE,), device=device
    )
    idx = starts.unsqueeze(1) + BATCH_OFFSETS.unsqueeze(0)
    batch = data[idx]
    return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()


def build_eval_batches(data):
    """Deterministic evenly spaced windows spanning the whole split."""
    max_start = len(data) - BLOCK_SIZE - 1
    n = max(1, EVAL_ITERS)
    if n == 1:
        starts = [0]
    else:
        starts = [int(round(i * max_start / (n - 1))) for i in range(n)]
    xs = torch.stack([data[start:start + BLOCK_SIZE] for start in starts])
    ys = torch.stack([data[start + 1:start + 1 + BLOCK_SIZE] for start in starts])
    return xs, ys


eval_batches = {
    "train": build_eval_batches(train_data),
    "val": build_eval_batches(val_data),
}


@torch.no_grad()
def estimate_loss():
    was_training = model.training
    model.eval()
    losses = {}
    for name, (x, y) in eval_batches.items():
        with autocast_context():
            logits = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)
            )
        losses[name] = loss.item()
    if was_training:
        model.train()
    return losses


def save_resume(step, best_val):
    if not IS_MAIN:
        return
    state = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val": best_val,
        "config": model_config,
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
    }
    atomic_torch_save(state, BEST_CHECKPOINT)
    print(f"  new best val {val_loss:.4f} -> saved {BEST_CHECKPOINT}")


# ---- resume --------------------------------------------------------------
start_step = 0
best_val = float("inf")
last_saved_step = -1

if CHECKPOINT.exists():
    saved = torch_load(CHECKPOINT, device)
    if isinstance(saved, dict) and "model" in saved:
        try:
            raw_model.load_state_dict(saved["model"])
        except RuntimeError as e:
            if IS_MAIN:
                print(f"Warning: checkpoint model mismatch ({e}); starting from scratch.")
        else:
            if "optimizer" in saved:
                try:
                    optimizer.load_state_dict(saved["optimizer"])
                except (KeyError, ValueError) as e:
                    if IS_MAIN:
                        print(f"Warning: could not restore optimizer ({e}).")
            if needs_scaler and "scaler" in saved:
                try:
                    scaler.load_state_dict(saved["scaler"])
                except (KeyError, ValueError) as e:
                    if IS_MAIN:
                        print(f"Warning: could not restore scaler ({e}).")
            start_step = int(saved.get("step", 0))
            best_val = float(saved.get("best_val", float("inf")))
            last_saved_step = start_step
            if IS_MAIN:
                print(
                    f"Resumed from step {start_step} "
                    f"(best val {best_val:.4f})"
                )
    elif isinstance(saved, dict) and "state_dict" in saved:
        try:
            raw_model.load_state_dict(saved["state_dict"])
            if IS_MAIN:
                print("Loaded legacy weights (starting at step 0).")
        except RuntimeError as e:
            if IS_MAIN:
                print(f"Warning: legacy checkpoint mismatch ({e}); starting from scratch.")
    elif isinstance(saved, dict):
        try:
            raw_model.load_state_dict(saved)
            if IS_MAIN:
                print("Loaded legacy weights (starting at step 0).")
        except RuntimeError as e:
            if IS_MAIN:
                print(f"Warning: legacy checkpoint mismatch ({e}); starting from scratch.")

compile_active = False
compress_name = None
train_model = raw_model

if COMPILE_REQUESTED:
    if IS_MAIN:
        print(f"Compiling model (mode={COMPILE_MODE}) — one-time warmup...", flush=True)
    try:
        train_model = torch.compile(
            raw_model, mode=COMPILE_MODE, dynamic=False
        )
        # Trigger compilation and backward once outside DDP, then discard grads.
        # Weights and optimizer state are untouched; RNG is reseeded after.
        raw_model.train()
        optimizer.zero_grad(set_to_none=True)
        xw, yw = get_batch(train_data)
        with autocast_context():
            logits_w = train_model(xw)
            loss_w = F.cross_entropy(
                logits_w.view(-1, logits_w.size(-1)), yw.view(-1)
            )
        if needs_scaler:
            scaler.scale(loss_w).backward()
        else:
            loss_w.backward()
        optimizer.zero_grad(set_to_none=True)
        compile_active = True
        if IS_MAIN:
            print("Compile warmup OK.", flush=True)
    except Exception as e:
        if IS_MAIN:
            print(
                f"torch.compile failed ({type(e).__name__}: {e}); using eager.",
                flush=True,
            )
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        train_model = raw_model
        optimizer.zero_grad(set_to_none=True)
        compile_active = False

if WORLD_SIZE > 1:
    # Data-parallel across GPUs. Each rank gets its own random stream below;
    # gradients are averaged, matching the single-GPU batch math.
    raw_model.train()
    ddp_kwargs = {"gradient_as_bucket_view": True}
    if USE_CUDA:
        ddp_kwargs["device_ids"] = [LOCAL_RANK]
    try:
        model = torch.nn.parallel.DistributedDataParallel(train_model, **ddp_kwargs)
    except (TypeError, RuntimeError):
        model = torch.nn.parallel.DistributedDataParallel(
            train_model, device_ids=([LOCAL_RANK] if USE_CUDA else None)
        )
    if COMPRESS_GRADIENTS:
        try:
            from torch.distributed.algorithms.ddp_comm_hooks import (
                default_hooks as ddp_hooks,
            )

            for hook_name in ("bf16_compress_hook", "fp16_compress_hook"):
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
    model = train_model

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
        f"config OK | vocab {len(tok)} | params {n_params:,} | "
        f"train chars {len(train_text):,} | val chars {len(val_text):,}"
    )
    print(
        f"device: {device} ({gpu_info}) | world: {WORLD_SIZE} | "
        f"optimizer: {'AdamW fused' if optimizer_fused else 'AdamW'} | "
        f"amp: {'on' if use_amp else 'off'}"
        + (f" ({str(amp_dtype).split('.')[-1]})" if use_amp else "")
        + f" | compile: {COMPILE_MODE if compile_active else 'off'}"
        + f" | ddp grad: {compress_name or 'fp32'}"
        + f" | grad clip: {config.GRAD_CLIP} | batch {BATCH_SIZE}"
        f" ({LOCAL_BATCH_SIZE}/gpu) | block {BLOCK_SIZE} | "
        f"steps {start_step}->{MAX_STEPS} | "
        f"lr {config.LEARNING_RATE:g}->{config.MIN_LR:g} | "
        f"warmup {config.WARMUP_STEPS} | wd {config.WEIGHT_DECAY}"
    )

if start_step == 0:
    losses = estimate_loss()
    if IS_MAIN:
        print(f"step 0: train {losses['train']:.4f} | val {losses['val']:.4f}")
    if losses["val"] < best_val:
        best_val = losses["val"]
        save_best(0, best_val)

model.train()
completed_step = start_step
loss_sum = torch.zeros((), device=device)
loss_count = 0
start_time = time.perf_counter()

try:
    for step in range(start_step, MAX_STEPS):
        lr = lr_for_step(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data)
        with autocast_context():
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad(set_to_none=True)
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

        completed_step = step + 1
        loss_sum += loss.detach()
        loss_count += 1

        if completed_step % EVAL_INTERVAL == 0 or completed_step == MAX_STEPS:
            losses = estimate_loss()
            improved = losses["val"] < best_val
            if improved:
                best_val = losses["val"]
                save_best(completed_step, best_val)
            elapsed = time.perf_counter() - start_time
            if IS_MAIN:
                print(
                    f"step {completed_step}: train {losses['train']:.4f} | "
                    f"val {losses['val']:.4f} | best {best_val:.4f} | "
                    f"lr {lr_for_step(completed_step):.2e} | {elapsed:.1f}s"
                )
            if completed_step % SAVE_INTERVAL == 0 or completed_step == MAX_STEPS:
                save_resume(completed_step, best_val)
                last_saved_step = completed_step
            loss_sum = torch.zeros((), device=device)
            loss_count = 0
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
        save_resume(completed_step, best_val)

if IS_MAIN:
    print(f"Resume checkpoint: {CHECKPOINT}")
    print(f"Best checkpoint:   {BEST_CHECKPOINT}")

if dist.is_initialized():
    try:
        dist.barrier()
    except Exception:
        pass
    dist.destroy_process_group()
