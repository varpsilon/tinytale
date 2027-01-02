"""Generate stories with a trained TinyTale checkpoint.

Positional CLI compatibility is preserved:

    python3 generate.py [prompt] [max_new_tokens] [temperature] [top_k] \
        [top_p] [repetition_penalty] [seed]

Defaults come from config.py. Works with new BPE checkpoints (default
checkpoints_bpe/) and legacy character-level checkpoints (checkpoints/ + the
79-token char tokenizer).

Sampling extras beyond the positional form:
    --frequency-penalty P   subtract P per prior occurrence of a token
    --presence-penalty P    subtract P once for any token already seen
    --no-repeat-ngram N     ban any token that would re-emit a seen N-gram
    --variations N          write N different tales (seeds seed..seed+N-1)

The final story is always tidy: it is trimmed to the last complete sentence,
never mid-word. The live stream is raw; the summary line reports the trimmed
counts.
"""

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import torch

import config
from model.transformer import GPT
from tokenizer import Tokenizer

CHECKPOINT_DIR = Path(os.environ.get("CHECKPOINT_DIR", config.CHECKPOINT_DIR))
PROMPT_DEFAULT = "Once upon a time"


def find_checkpoint():
    """Prefer repo-root best.pt, then checkpoints_bpe/, then legacy checkpoints/."""
    if "CHECKPOINT_DIR" in os.environ:
        dirs = [Path(CHECKPOINT_DIR)]
    else:
        dirs = []
        seen = set()
        for directory in (Path("."), Path("checkpoints_bpe"), Path("checkpoints")):
            resolved = directory.resolve()
            if resolved not in seen:
                seen.add(resolved)
                dirs.append(directory)
    for directory in dirs:
        best = directory / "best.pt"
        latest = directory / "model.pt"
        if best.exists():
            return best
        if latest.exists():
            return latest
    searched = ", ".join(str(d / "best.pt") + " / " + str(d / "model.pt") for d in dirs)
    raise FileNotFoundError(f"No checkpoint found. Searched: {searched}")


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


def line(char="─", width=58):
    return char * width


def _terminal_width():
    try:
        return shutil.get_terminal_size((80, 24)).columns
    except OSError:
        return 80


class StoryFormatter:
    """Word-wrapped paragraph formatting for the streamed story.

    Words never break, lines stay within a sane width, paragraphs are
    separated by exactly one blank line, and no line starts or ends with
    stray whitespace. The prompt becomes the story's title line.
    """

    def __init__(self, width=None):
        cols = _terminal_width()
        self.width = width or min(76, max(40, cols - 2))
        self.col = 0   # 0 means "fresh line"
        self.word = []
        self.gap = False

    def feed(self, text):
        for ch in text:
            if ch in "\r\t":
                ch = " "
            if ch == "\n":
                self._word()
                if self.col:
                    print()
                    self.col = 0
                self.gap = True
            elif ch == " ":
                self._word()
            else:
                self.word.append(ch)

    def _word(self):
        if not self.word:
            return
        w = "".join(self.word)
        self.word.clear()
        if self.gap:
            print()  # exactly one blank line before a paragraph
            self.gap = False
        while len(w) > self.width:
            print(w[: self.width])
            w = w[self.width :]
            self.col = 0
        if self.col == 0:
            print(w, end="")
            self.col = len(w)
        elif self.col + 1 + len(w) <= self.width:
            print(" " + w, end="")
            self.col += 1 + len(w)
        else:
            print()
            print(w, end="")
            self.col = len(w)

    def flush(self):
        self._word()
        if self.col:
            print()
            self.col = 0



def use_color():
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def say(msg, code, file=sys.stdout):
    if use_color():
        print(f"\033[{code}m{msg}\033[0m", file=file)
    else:
        print(msg, file=file)








def fail(msg):
    say(msg, "31", file=sys.stderr)


def format_seconds(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m {secs:02d}s"


def main():
    import argparse
    import time

    parser = argparse.ArgumentParser(
        description="Generate stories with a trained TinyTale checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Compatible with the old positional form:\n"
            '  python3 generate.py "Once upon a time" 400 0.8 40 0.95 1.1 42\n\n'
            "Livelier sampling in one go:\n"
            '  python3 generate.py "Once upon a time" --frequency-penalty 0.4 \\\n'
            "      --no-repeat-ngram 8 --variations 3 --save tale.txt\n\n"
            "Checkpoint discovery checks, in order: repo root, checkpoints_bpe/, checkpoints/.\n"
            "Override with CHECKPOINT_DIR or --checkpoint /path/to/file.pt."
        ),
    )
    parser.add_argument("prompt", nargs="?", default=PROMPT_DEFAULT)
    parser.add_argument(
        "max_new_tokens",
        nargs="?",
        type=int,
        default=int(getattr(config, "GENERATE_MAX_TOKENS", 600)),
    )
    parser.add_argument(
        "temperature",
        nargs="?",
        type=float,
        default=float(getattr(config, "TEMPERATURE", 0.8)),
    )
    parser.add_argument(
        "top_k", nargs="?", type=int, default=int(getattr(config, "TOP_K", 40))
    )
    parser.add_argument(
        "top_p", nargs="?", type=float, default=float(getattr(config, "TOP_P", 0.95))
    )
    parser.add_argument(
        "repetition_penalty",
        nargs="?",
        type=float,
        default=float(getattr(config, "REPETITION_PENALTY", 1.1)),
    )
    parser.add_argument(
        "seed", nargs="?", type=int, default=int(getattr(config, "SEED", 42))
    )
    parser.add_argument(
        "--frequency-penalty",
        type=float,
        default=float(getattr(config, "FREQUENCY_PENALTY", 0.0)),
        help="subtract this from a token's logit for each prior occurrence "
        "(0 = off). ~0.3–0.6 makes long tales less loopy.",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=float(getattr(config, "PRESENCE_PENALTY", 0.0)),
        help="subtract this once for any token that already appeared "
        "(0 = off). nudges the tale toward new subjects.",
    )
    parser.add_argument(
        "--no-repeat-ngram",
        type=int,
        metavar="N",
        default=int(getattr(config, "NO_REPEAT_NGRAM", 0)),
        help="ban any token that would re-emit a seen N-gram (0 = off). "
        "8 is a sane floor for loop-prone small models.",
    )
    parser.add_argument(
        "--variations",
        type=int,
        metavar="N",
        default=int(getattr(config, "VARIATIONS", 1)),
        help="write N takes of the same spark in one run (seeds seed, seed+1, ...).",
    )
    parser.add_argument(
        "--checkpoint",
        metavar="PATH",
        help="load a specific checkpoint instead of auto-discovery",
    )
    parser.add_argument(
        "--save",
        metavar="PATH",
        help="write the trimmed story to PATH (with --variations N, files "
        "are named NAME-1.EXT ... NAME-N.EXT)",
    )
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("max_new_tokens must be at least 1")
    if args.temperature < 0:
        parser.error("temperature must be >= 0")
    if args.top_k < 0:
        parser.error("top_k must be >= 0 (0 disables top-k)")
    if not (0.0 < args.top_p <= 1.0):
        parser.error("top_p must be in (0, 1]")
    if args.repetition_penalty < 1.0:
        parser.error("repetition_penalty must be >= 1.0")
    if args.frequency_penalty < 0.0:
        parser.error("frequency_penalty must be >= 0.0 (0 disables)")
    if args.presence_penalty < 0.0:
        parser.error("presence_penalty must be >= 0.0 (0 disables)")
    if args.no_repeat_ngram < 0:
        parser.error("no_repeat_ngram must be >= 0 (0 disables)")
    if args.variations < 1:
        parser.error("variations must be at least 1")

    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
        if not checkpoint.exists():
            fail(f"No checkpoint at {checkpoint}")
            return 1
    else:
        try:
            checkpoint = find_checkpoint()
        except FileNotFoundError as exc:
            fail(str(exc))
            return 1

    prompt = args.prompt.strip() or PROMPT_DEFAULT
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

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
        fail(f"Unrecognized checkpoint weights in {checkpoint}")
        return 1
    for prefix in ("module.", "_orig_mod."):
        if weights and all(k.startswith(prefix) for k in weights):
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
        fail(
            f"Tokenizer vocab size ({len(tok)}) does not match checkpoint ({vocab_size})."
        )
        return 1

    model = GPT(vocab_size, block_size, embedding_dim, n_head, n_layer, dropout).to(
        device
    )
    try:
        model.load_state_dict(weights)
    except RuntimeError as e:
        fail(f"Checkpoint weights do not match checkpoint architecture: {e}")
        return 1
    del weights, state
    model.eval()

    ids = tok.encode(prompt)
    if not ids:
        fail("Prompt encoded to zero tokens.")
        return 1

    blocked_ids = blocked_generation_ids(tok)
    prompt_text = tok.decode(ids)

    def save_path_for(base, take):
        if args.variations == 1:
            return base
        suffix = base.suffix
        stem = base.name[: -len(suffix)] if suffix else base.name
        return base.with_name(f"{stem}-{take}{suffix}")

    for take in range(1, args.variations + 1):
        take_seed = args.seed + take - 1
        torch.manual_seed(take_seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(take_seed)

        if args.variations > 1:
            print()
            print(f"take {take}/{args.variations} · seed {take_seed}")

        formatter = StoryFormatter()
        formatter.feed(prompt)

        x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        emitted_text = ""

        def on_token(_next_id, generated, _new_tokens):
            nonlocal emitted_text
            full_text = tok.decode(generated[0].tolist())
            cut = full_text.rfind("\ufffd")
            clean = full_text if cut == -1 else full_text[:cut]
            body = clean[len(prompt_text) :] if clean.startswith(prompt_text) else clean
            delta = body[len(emitted_text) :] if body.startswith(emitted_text) else body
            if delta:
                emitted_text += delta
                formatter.feed(delta)

        t_generate = time.perf_counter()
        try:
            out = model.generate(
                x,
                args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                eos_id=tok.eos_id,
                blocked_ids=blocked_ids,
                stream=on_token,
                frequency_penalty=args.frequency_penalty,
                presence_penalty=args.presence_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram,
            )
        except KeyboardInterrupt:
            print()
            fail("interrupted — the engine is winding down…")
            return 130

        elapsed = time.perf_counter() - t_generate
        all_ids = out[0].tolist()
        finish = "eos" if all_ids and all_ids[-1] == tok.eos_id else "length"
        # EOS is part of the sequence now; decode without it so the saved
        # story is clean text.
        body_ids = [i for i in all_ids if i != tok.eos_id]
        new_tokens = len(body_ids) - len(ids)
        full_text = tok.decode(body_ids)
        result = trim_clean_end(prompt_text, full_text, eos_token=tok.eos_token)

        formatter.flush()
        print()
        print(line("─", 58))
        print()
        word_count = len(result.split())
        tps = new_tokens / elapsed if elapsed > 0 else 0.0
        speed = format_seconds(elapsed)
        finish_text = "found its ending" if finish == "eos" else "stopped at the length cap"
        take_note = f" · take {take} of {args.variations}" if args.variations > 1 else ""
        print(
            f"{word_count:,} words in {speed} · {tps:.1f} tok/s · "
            f"{finish_text} · seed {take_seed}{take_note}"
        )

        if args.save:
            path = save_path_for(Path(args.save), take)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(result.rstrip() + "\n", encoding="utf-8")
                print(f"saved: {path}")
            except OSError as exc:
                fail(f"could not save story: {exc}")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
