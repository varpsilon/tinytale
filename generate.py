"""Generate stories with a trained TinyTale checkpoint.

Positional CLI compatibility is preserved:

    python3 generate.py [prompt] [max_new_tokens] [temperature] [top_k] \
        [top_p] [repetition_penalty] [seed]

Defaults come from config.py. Works with new BPE checkpoints (default
checkpoints_bpe/) and legacy character-level checkpoints (checkpoints/ + the
79-token char tokenizer).
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import torch

import config
from model.transformer import GPT
from tokenizer import Tokenizer

CHECKPOINT_DIR = Path(os.environ.get("CHECKPOINT_DIR", config.CHECKPOINT_DIR))


def find_checkpoint():
    """Prefer best.pt, then latest model.pt; fall back to legacy checkpoints/."""
    if "CHECKPOINT_DIR" in os.environ:
        dirs = [CHECKPOINT_DIR]
    else:
        dirs = [CHECKPOINT_DIR]
        legacy = Path("checkpoints")
        if legacy != CHECKPOINT_DIR:
            dirs.append(legacy)
    for directory in dirs:
        best = directory / "best.pt"
        latest = directory / "model.pt"
        if best.exists():
            return best
        if latest.exists():
            return latest
    searched = ", ".join(str(d / "best.pt") + " / " + str(d / "model.pt") for d in dirs)
    raise FileNotFoundError(
        f"Model not found. Searched: {searched} (train first with train.py)"
    )


def torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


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
        if tok_path.exists():
            h.update(tok_path.read_bytes())
    return h.hexdigest()


def load_matching_tokenizer(vocab_size, tok_meta):
    """Load the tokenizer matching checkpoint metadata; support legacy chars."""
    if tok_meta:
        kind = tok_meta.get("kind")
        expected_sha = tok_meta.get("sha256")
        candidates = []
        if tok_meta.get("file"):
            candidates.append(Path(tok_meta["file"]))
        if kind == "char":
            candidates.append(Path("tokenizer/vocab.json"))
        else:
            candidates.append(Path(config.TOKENIZER_FILE))
            candidates.append(Path("tokenizer/vocab_bpe.json"))
        seen = set()
        mismatches = []
        for path in candidates:
            key = str(path.resolve()) if path.exists() else str(path)
            if key in seen:
                continue
            seen.add(key)
            if not path.exists():
                continue
            if expected_sha is not None:
                actual_sha = tokenizer_signature(path)
                if actual_sha != expected_sha:
                    mismatches.append(f"{path} (sha256 mismatch)")
                    continue
            tok = Tokenizer.load(path)
            if tok.kind != kind:
                mismatches.append(f"{path} (kind {tok.kind} != {kind})")
                continue
            if len(tok) != vocab_size:
                mismatches.append(f"{path} (vocab {len(tok)} != {vocab_size})")
                continue
            if tok_meta.get("eos_id") is not None and tok.eos_id != tok_meta["eos_id"]:
                mismatches.append(f"{path} (eos id mismatch)")
                continue
            return tok
        detail = "; ".join(mismatches) if mismatches else "no candidate files exist"
        raise ValueError(
            f"Could not load a tokenizer compatible with checkpoint metadata: {detail}"
        )

    # Legacy weight-only checkpoint: infer by vocab size from available files.
    candidates = [
        Path("tokenizer/vocab.json"),
        Path(config.TOKENIZER_FILE),
        Path("tokenizer/vocab_bpe.json"),
    ]
    seen = set()
    for path in candidates:
        if not path.exists() or str(path) in seen:
            continue
        seen.add(str(path))
        try:
            tok = Tokenizer.load(path)
        except Exception:
            continue
        if len(tok) == vocab_size:
            return tok
    raise ValueError(
        f"No tokenizer with vocab size {vocab_size} found for this checkpoint."
    )


ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "st",
    "prof",
    "capt",
    "col",
    "gen",
    "sr",
    "jr",
    "vs",
    "etc",
    "mt",
    "ft",
    "rev",
    "hon",
    "sir",
    "madam",
    "mme",
    "mlle",
    "mdme",
    "no",
    "fig",
    "vol",
    "ch",
    "chap",
}
SENTENCE_END_RE = re.compile(r'[.!?…](?:["\'”’)\]]+)?(?=\s|$)')


def blocked_generation_ids(tok):
    """Token ids that would decode to invalid/control text (e.g. stray bytes)."""
    blocked = []
    for i in range(len(tok)):
        if i == tok.eos_id:
            continue
        if tok.kind == "char" and i == 0:
            blocked.append(i)
            continue
        text = tok.decode([i])
        if not text:
            blocked.append(i)
            continue
        for ch in text:
            code = ord(ch)
            if ch == "\ufffd" or code == 127 or (code < 32 and ch != "\n"):
                blocked.append(i)
                break
    return blocked


def quote_states(text):
    """Track whether double and single quotes are open after each char."""
    states = []
    double_open = False
    single_open = False
    for i, ch in enumerate(text):
        prev = text[i - 1] if i else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if ch == '"':
            double_open = not double_open
        elif ch == "“":
            double_open = True
        elif ch == "”":
            double_open = False
        elif ch == "'":
            if prev.isalnum() and nxt.isalnum():
                pass
            elif single_open:
                if not prev.isspace():
                    single_open = False
            elif not prev or prev.isspace() or prev in "([{—–-":
                single_open = True
        elif ch == "‘":
            single_open = True
        elif ch == "’":
            if single_open and not (prev.isalnum() and nxt.isalnum()):
                single_open = False
        states.append((double_open, single_open))
    return states


def trim_clean_end(prompt_text, full_text, eos_token=None):
    """Keep prompt + a clean ending at a sentence boundary, never mid-word."""
    cont = full_text
    prefix = prompt_text
    if prefix and full_text.startswith(prefix):
        cont = full_text[len(prefix) :]
    else:
        prefix = ""
    if eos_token:
        cont = cont.replace(eos_token, "")
    cont = cont.rstrip()
    if not cont:
        return prefix.rstrip()

    states = quote_states(prefix + cont)
    balanced = not states or states[-1] == (False, False)

    # Already ends at a complete sentence with no dangling quote.
    if balanced and re.search(r'[.!?…](?:["\'”’)\]]+)?$', cont):
        return (prefix + cont).rstrip()

    # Otherwise walk back to the last real sentence boundary.
    for match in reversed(list(SENTENCE_END_RE.finditer(cont))):
        end = len(prefix) + match.end()
        if states[end - 1] != (False, False):
            continue
        before = cont[: match.start()]
        word_match = re.search(r"([A-Za-z]+)$", before)
        word = word_match.group(1) if word_match else ""
        if word.lower() in ABBREVIATIONS or (len(word) == 1 and word.isupper()):
            continue
        candidate = cont[: match.end()].rstrip()
        if candidate:
            return (prefix + candidate).rstrip()

    # Last-resort fallback: keep whole words and mark the truncation.
    stripped = cont.rstrip()
    if stripped:
        if cont and not cont[-1].isspace():
            # The last token may be a partial word; drop it.
            cut = max(stripped.rfind(" "), stripped.rfind("\n"), stripped.rfind("\t"))
            if cut > 0:
                stripped = stripped[:cut].rstrip()
        if stripped and not re.search(r"[.!?…]$", stripped):
            stripped = stripped.rstrip(" ,;:")
            if stripped:
                stripped += "..."
        cont = stripped
    return (prefix + cont).rstrip()


def print_help():
    print(
        "usage: python3 generate.py [prompt] [max_new_tokens] [temperature] "
        "[top_k] [top_p] [repetition_penalty] [seed]\n\n"
        "all positional args are optional. temperature=0 gives greedy decoding.\n"
        "checkpoint discovery prefers best.pt, then model.pt in checkpoints_bpe/\n"
        "(override with CHECKPOINT_DIR).\n\n"
        "defaults:\n"
        "  prompt              Once upon a time\n"
        f"  max_new_tokens      {getattr(config, 'GENERATE_MAX_TOKENS', 600)}\n"
        f"  temperature         {getattr(config, 'TEMPERATURE', 0.8)}\n"
        f"  top_k               {getattr(config, 'TOP_K', 40)}\n"
        f"  top_p               {getattr(config, 'TOP_P', 0.95)}\n"
        f"  repetition_penalty  {getattr(config, 'REPETITION_PENALTY', 1.1)}\n"
        f"  seed                {getattr(config, 'SEED', 42)}\n\n"
        "examples:\n"
        "  python3 generate.py\n"
        '  python3 generate.py "Once upon a time" 600 0.8 40 0.95 1.1 42'
    )


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print_help()
        return

    checkpoint = find_checkpoint()

    prompt = sys.argv[1] if len(sys.argv) > 1 else "Once upon a time"
    max_new_tokens = (
        int(sys.argv[2])
        if len(sys.argv) > 2
        else int(getattr(config, "GENERATE_MAX_TOKENS", 600))
    )
    temperature = (
        float(sys.argv[3])
        if len(sys.argv) > 3
        else float(getattr(config, "TEMPERATURE", 0.8))
    )
    top_k = int(sys.argv[4]) if len(sys.argv) > 4 else int(getattr(config, "TOP_K", 40))
    top_p = (
        float(sys.argv[5])
        if len(sys.argv) > 5
        else float(getattr(config, "TOP_P", 0.95))
    )
    repetition_penalty = (
        float(sys.argv[6])
        if len(sys.argv) > 6
        else float(getattr(config, "REPETITION_PENALTY", 1.1))
    )
    seed = int(sys.argv[7]) if len(sys.argv) > 7 else int(getattr(config, "SEED", 42))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    state = torch_load(checkpoint, device)
    if isinstance(state, dict) and "model" in state:
        cfg = state.get("config") or {}
        tok_meta = state.get("tokenizer")
        weights = state["model"]
    elif isinstance(state, dict) and "state_dict" in state:
        cfg = state.get("config") or {}
        tok_meta = state.get("tokenizer")
        weights = state["state_dict"]
    else:
        cfg = {}
        tok_meta = None
        weights = state

    if not isinstance(weights, dict):
        raise ValueError(f"Unrecognized checkpoint weights in {checkpoint}")
    if weights:
        for prefix in ("module.", "_orig_mod."):
            if all(k.startswith(prefix) for k in weights):
                weights = {k[len(prefix) :]: v for k, v in weights.items()}
                break

    if cfg:
        embedding_dim = cfg.get("n_embd", config.N_EMBD)
        n_layer = cfg.get("n_layer", config.N_LAYER)
        vocab_size = cfg.get("vocab_size", int(weights["word_pot.weight"].shape[0]))
        block_size = cfg.get("block_size", config.BLOCK_SIZE)
        n_head = cfg.get("n_head", config.N_HEAD)
        dropout = cfg.get("dropout", config.DROPOUT)
    else:
        # Legacy weight-only checkpoint: infer architecture from tensors.
        embedding_dim = int(weights["word_pot.weight"].shape[1])
        vocab_size = int(weights["word_pot.weight"].shape[0])
        block_size = int(weights["spot_pot.weight"].shape[0])
        layer_ids = {int(k.split(".")[1]) for k in weights if k.startswith("blocks.")}
        n_layer = max(layer_ids) + 1 if layer_ids else config.N_LAYER
        n_head = embedding_dim // 64 if embedding_dim % 64 == 0 else config.N_HEAD
        dropout = config.DROPOUT

    tok = load_matching_tokenizer(vocab_size, tok_meta)
    if len(tok) != vocab_size:
        raise ValueError(
            f"Tokenizer vocab size ({len(tok)}) does not match checkpoint ({vocab_size})."
        )

    model = GPT(vocab_size, block_size, embedding_dim, n_head, n_layer, dropout).to(
        device
    )
    try:
        model.load_state_dict(weights)
    except RuntimeError as e:
        raise ValueError(
            f"Checkpoint weights do not match checkpoint architecture: {e}"
        ) from e
    del weights, state
    model.eval()

    if not prompt.strip():
        prompt = "Once upon a time"
    ids = tok.encode(prompt)
    if not ids:
        raise ValueError("Prompt encoded to zero tokens.")
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    blocked_ids = blocked_generation_ids(tok)
    out = model.generate(
        x,
        max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_id=tok.eos_id,
        blocked_ids=blocked_ids,
    )
    prompt_text = tok.decode(ids)
    full_text = tok.decode(out[0].tolist())
    result = trim_clean_end(prompt_text, full_text, eos_token=tok.eos_token)
    print(result)


if __name__ == "__main__":
    main()
