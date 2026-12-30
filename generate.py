import os
import sys
from pathlib import Path

import torch

import config
from model.transformer import GPT
from tokenizer import Tokenizer

# Prefer the best validation checkpoint; fall back to the latest resume model.
CHECKPOINT_DIR = Path(os.environ.get("CHECKPOINT_DIR", config.CHECKPOINT_DIR))
BEST_CHECKPOINT = CHECKPOINT_DIR / "best.pt"
LATEST_CHECKPOINT = CHECKPOINT_DIR / "model.pt"
CHECKPOINT = BEST_CHECKPOINT if BEST_CHECKPOINT.exists() else LATEST_CHECKPOINT

if not CHECKPOINT.exists():
    raise FileNotFoundError(
        f"Model not found: {CHECKPOINT} (train first with train.py)"
    )

prompt = sys.argv[1] if len(sys.argv) > 1 else "Once upon a time"
max_new_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 500
temperature = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
top_k = int(sys.argv[4]) if len(sys.argv) > 4 else 40

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.set_float32_matmul_precision("high")

tok = Tokenizer.load("tokenizer/vocab.json")

try:
    state = torch.load(CHECKPOINT, map_location=device, weights_only=False)
except TypeError:
    state = torch.load(CHECKPOINT, map_location=device)

# Extract the model state dict (handle both new and legacy formats)
if isinstance(state, dict) and "model" in state:
    cfg = state.get("config") or {}
    state = state["model"]
elif isinstance(state, dict) and "state_dict" in state:
    cfg = state.get("config") or {}
    state = state["state_dict"]
else:
    cfg = {}

if cfg:
    # Modern checkpoint: full architecture saved next to the weights.
    embedding_dim = cfg.get("n_embd", config.N_EMBD)
    n_layer = cfg.get("n_layer", config.N_LAYER)
    vocab_size = cfg.get("vocab_size", config.VOCAB_SIZE)
    block_size = cfg.get("block_size", config.BLOCK_SIZE)
    n_head = cfg.get("n_head", config.N_HEAD)
    dropout = cfg.get("dropout", config.DROPOUT)
else:
    # Legacy checkpoint: infer from the tensors.
    embedding_dim = state["word_pot.weight"].shape[1]
    layer_ids = {int(k.split(".")[1]) for k in state if k.startswith("blocks.")}
    n_layer = max(layer_ids) + 1 if layer_ids else config.N_LAYER
    vocab_size = config.VOCAB_SIZE
    block_size = config.BLOCK_SIZE
    n_head = config.N_HEAD
    dropout = config.DROPOUT

if len(tok) != vocab_size:
    raise ValueError(
        f"Tokenizer vocab size ({len(tok)}) does not match checkpoint ({vocab_size})."
    )

model = GPT(
    vocab_size, block_size, embedding_dim, n_head, n_layer, dropout
).to(device)
model.load_state_dict(state)
model.eval()

ids = tok.encode(prompt)
x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
out = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
print(tok.decode(out[0].tolist()))
