"""Warm-model engine for iniesta.

Loads the TinyTale TaleWizard checkpoint once per chosen checkpoint and keeps
it resident. Generation replicates ``model.transformer.TaleWizard.generate``
(KV-cached, block-512 re-anchoring) but yields tokens as they are decoded so
the web UI can stream them over SSE.

Reused from the training repo (not re-implemented):
  - checkpoints: <repo root>/best.pt (preferred) and model.pt; $INIESTA_CHECKPOINT_DIR overrides the directory
  - tokenizer:   tokenizer/vocab_bpe.json via generate.load_matching_tokenizer
  - blocked ids: generate.blocked_generation_ids (never emit control bytes)
  - tidy trim:   generate.trim_clean_end (never end mid-word / mid-sentence)
"""

from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)  # repo helpers resolve tokenizer paths from cwd

import torch

import generate as repo_generate
from model.transformer import GPT

CHECKPOINT_DIR = Path(os.environ.get("INIESTA_CHECKPOINT_DIR", REPO_ROOT)).resolve()
CHECKPOINTS = {
    "best": {
        "label": "best.pt",
        "path": CHECKPOINT_DIR / "best.pt",
        "ink": "The chosen ink",
        "blurb": "Validation-selected checkpoint.",
    },
    "latest": {
        "label": "model.pt",
        "path": CHECKPOINT_DIR / "model.pt",
        "ink": "The fresh ink",
        "blurb": "Latest resume state. Carries optimizer baggage; slower to wake.",
    },
}

APP_ROOT = Path(__file__).resolve().parents[1]
VENDORED_TOKENIZER = APP_ROOT / "vendor" / "tokenizer"


def _load_tokenizer(tok_meta, vocab_size=None):
    """Load the tokenizer these checkpoints were trained with.

    Candidates in order: $INIESTA_TOKENIZER_DIR, the vendored training-time
    copy (vendor/tokenizer/), then the repo-root tokenizer/ (which was
    intentionally retrained for the next run and will not match). Strict
    sha256 check against the checkpoint's recorded signature — a mismatched
    tokenizer would encode prompts into the wrong id stream.
    """
    if not tok_meta:
        return repo_generate.load_matching_tokenizer(vocab_size, None)

    kind = tok_meta.get("kind")
    expected_sha = tok_meta.get("sha256")
    candidates = []
    env_dir = os.environ.get("INIESTA_TOKENIZER_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(VENDORED_TOKENIZER)
    candidates.append(REPO_ROOT / "tokenizer")

    expected_file = tok_meta.get("file", "tokenizer/vocab_bpe.json")
    mismatches, tok_cls = [], None
    for root in candidates:
        vocab_file = root / Path(expected_file).name
        if not vocab_file.exists():
            continue
        if expected_sha is not None:
            try:
                actual = repo_generate.tokenizer_signature(vocab_file)
            except Exception as exc:
                mismatches.append(f"{vocab_file} ({exc})")
                continue
            if actual != expected_sha:
                mismatches.append(f"{vocab_file} (sha256 mismatch — {root})")
                continue
        from tokenizer import Tokenizer

        tok_cls = Tokenizer.load(vocab_file)
        if tok_cls.kind != kind:
            mismatches.append(f"{vocab_file} (kind {tok_cls.kind} != {kind})")
            tok_cls = None
            continue
        return tok_cls
    detail = (
        "; ".join(mismatches) if mismatches else "no candidate tokenizer dirs exist"
    )
    raise ValueError(
        f"No tokenizer matching the checkpoint's recorded signature was found. "
        f"Searched: {', '.join(str(c) for c in candidates)}. Details: {detail}. "
        f"Set INIESTA_TOKENIZER_DIR to the tokenizer that shipped with the training run."
    )


MAX_NEW_TOKENS = 1200
ENGINE_VERSION = 1


def _checkpoint_info(entry: dict) -> dict:
    path = entry["path"]
    info = {
        "label": entry["label"],
        "ink": entry["ink"],
        "blurb": entry["blurb"],
        "exists": path.exists(),
        "size_mb": round(path.stat().st_size / 1e6, 1) if path.exists() else None,
        "step": None,
        "val_loss": None,
    }
    meta_path = path.with_suffix(".meta.json")
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            info["step"] = meta.get("step")
            info["val_loss"] = meta.get("val_loss")
        except Exception:
            pass
    return info


class StoryEngine:
    def __init__(self) -> None:
        n_threads = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        )
        torch.set_num_threads(max(1, n_threads or 1))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # already set
        torch.set_float32_matmul_precision("high")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._busy = threading.Lock()  # one tale at a time (used by the API layer)
        self._cancel = threading.Event()
        self._loading: str | None = None
        self._load_error: str | None = None
        self._model: GPT | None = None
        self._tok = None
        self._blocked = None
        self.resident: str | None = None
        self._meta: dict[str, dict] = {}

    # ------------------------------------------------------------------ load
    def status(self) -> dict:
        infos = {}
        for key, entry in CHECKPOINTS.items():
            info = _checkpoint_info(entry)
            info.update(self._meta.get(key, {}))
            info["resident"] = self.resident == key
            infos[key] = info
        return {
            "ready": self._model is not None,
            "loading": self._loading is not None,
            "loading_which": self._loading,
            "error": self._load_error,
            "resident": self.resident,
            "device": self.device,
            "threads": torch.get_num_threads(),
            "checkpoints": infos,
        }

    def load(self, name: str) -> dict:
        if name not in CHECKPOINTS:
            raise ValueError(f"unknown checkpoint {name!r}")
        if self.resident == name and self._model is not None:
            return {"resident": name, "loaded": False}
        path = CHECKPOINTS[name]["path"]
        if not path.exists():
            self._load_error = f"checkpoint not found: {path}"
            raise FileNotFoundError(f"checkpoint not found: {path}")

        # Evict the old model first so peak RSS stays bounded on small RAM.
        self._model = None
        self._tok = None
        self._blocked = None
        self.resident = None
        gc.collect()

        self._loading = name
        self._load_error = None
        t0 = time.perf_counter()
        try:
            state = repo_generate.torch_load(path, self.device)
            cfg, tok_meta, weights = _unwrap_checkpoint(
                state
            )  # step/val_loss ride in cfg
            vocab_size, block_size, n_embd, n_layer, n_head, dropout = _architecture(
                cfg, weights
            )
            tok = _load_tokenizer(tok_meta, vocab_size)
            if tok_meta is None and len(tok) != vocab_size:
                raise ValueError(
                    f"tokenizer vocab ({len(tok)}) != checkpoint vocab ({vocab_size})"
                )
            model = GPT(vocab_size, block_size, n_embd, n_head, n_layer, dropout).to(
                self.device
            )
            model.load_state_dict(weights)
            del weights, state
            model.eval()
            self._blocked = repo_generate.blocked_generation_ids(tok)
            self._model = model
            self._tok = tok
            self.resident = name
            self._meta[name] = {
                "load_seconds": round(time.perf_counter() - t0, 2),
                "params": sum(p.numel() for p in model.parameters()),
                "block_size": block_size,
                "vocab_size": vocab_size,
                "step": cfg.get("step"),
                "val_loss": cfg.get("val_loss"),
            }
            _write_meta_cache(path, self._meta[name])
            gc.collect()
            return {"resident": name, "loaded": True}
        except Exception as exc:  # surfaced via /api/status so the UI can show it
            self._load_error = f"{type(exc).__name__}: {exc}"
            self._model = None
            self._tok = None
            self.resident = None
            raise
        finally:
            self._loading = None

    # -------------------------------------------------------------- generate
    def cancel(self) -> None:
        self._cancel.set()

    def generate_stream(self, req: dict):
        """Yield engine events: {"type": ..., ...}. Caller holds the busy lock."""
        self._cancel.clear()
        name = req["checkpoint"]
        if self.resident != name:
            yield {"type": "loading", "checkpoint": name}
            try:
                self.load(name)
            except Exception as exc:
                yield {
                    "type": "error",
                    "message": f"Could not wake {CHECKPOINTS[name]['label']}: {exc}",
                }
                return
        model, tok = self._model, self._tok
        assert model is not None and tok is not None

        prompt_text = req["prompt"]
        ids = tok.encode(prompt_text)
        if not ids:
            yield {
                "type": "error",
                "message": "That spark encoded to nothing. Give the page a few more words.",
            }
            return

        torch.manual_seed(int(req["seed"]))
        if self.device == "cuda":
            torch.cuda.manual_seed_all(int(req["seed"]))

        x = torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0)
        blocked = torch.tensor(self._blocked, dtype=torch.long, device=self.device)

        max_new = int(req["max_new_tokens"])
        temperature = float(req["temperature"])
        top_k = int(req["top_k"]) or None
        top_p = float(req["top_p"])
        top_p = top_p if 0.0 < top_p < 1.0 else None
        rep_pen = float(req["repetition_penalty"])
        halt_phrases = [
            p for p in (req.get("halt_phrase") or "").split("\n") if p.strip()
        ]
        tidy = bool(req.get("tidy_ending", True))

        yield {
            "type": "begin",
            "prompt_tokens": len(ids),
            "checkpoint": name,
            "seed": int(req["seed"]),
            "block_size": model.block_size,
        }

        t0 = time.perf_counter()
        emitted_text = ""
        new_tokens = 0
        finish = "length"
        generated = x
        prompt_dec = tok.decode(ids)  # decoded prompt once; decodes append-only

        with torch.inference_mode():
            context = x[:, -model.block_size :]
            logits, cache = model(context, use_cache=True)
            logits = logits.float()
            half = max(1, model.block_size // 2)

            for _ in range(max_new):
                if self._cancel.is_set():
                    finish = "cancelled"
                    break
                next_id = GPT._sample_next(
                    logits[:, -1, :],
                    generated,
                    temperature,
                    top_k,
                    top_p,
                    rep_pen,
                    blocked,
                )
                if tok.eos_id is not None and bool((next_id == tok.eos_id).all()):
                    finish = "eos"
                    break
                generated = torch.cat([generated, next_id], dim=1)
                new_tokens += 1

                # Stream clean text: decode everything, hold back any trailing
                # replacement char (a multi-byte UTF-8 char split across tokens).
                # Decode of the growing sequence is append-only, so slicing off
                # the prompt prefix stays valid.
                full_txt = tok.decode(generated[0].tolist())
                cut = full_txt.rfind("\ufffd")
                clean = full_txt if cut == -1 else full_txt[:cut]
                body = (
                    clean.removeprefix(prompt_dec)
                )
                delta = (
                    body.removeprefix(emitted_text)
                )
                if delta:
                    emitted_text += delta
                    yield {"type": "token", "delta": delta, "tokens": new_tokens}
                if new_tokens % 8 == 0:
                    el = time.perf_counter() - t0
                    yield {
                        "type": "stats",
                        "tokens": new_tokens,
                        "elapsed": round(el, 2),
                        "tps": round(new_tokens / el, 2) if el > 0 else 0.0,
                    }
                if halt_phrases:
                    for phrase in halt_phrases:
                        hit = emitted_text.find(phrase)
                        if hit != -1:
                            emitted_text = emitted_text[:hit]
                            finish = "halt"
                            break
                    if finish == "halt":
                        break

                cache_len = cache[0][0].shape[2]
                if cache_len + 1 > model.block_size:
                    context = generated[:, -half:]
                    logits, cache = model(context, use_cache=True)
                    logits = logits.float()
                else:
                    logits, cache = model(next_id, kv_cache=cache, use_cache=True)
                    logits = logits.float()

        elapsed = time.perf_counter() - t0
        full_text = tok.decode(generated[0].tolist())
        if tidy:
            trimmed = repo_generate.trim_clean_end(
                prompt_text, full_text, eos_token=tok.eos_token
            )
            if halt_phrases:
                for phrase in halt_phrases:
                    hit = trimmed.find(phrase, len(prompt_text))
                    if hit != -1:
                        trimmed = trimmed[:hit].rstrip()
                        break
            story = trimmed
        else:
            story = (
                full_text.replace(tok.eos_token or "", "")
                if tok.eos_token
                else full_text
            )
            if halt_phrases:
                for phrase in halt_phrases:
                    hit = story.find(phrase, len(prompt_text))
                    if hit != -1:
                        story = story[:hit].rstrip()
                        break
        story = story.replace("\ufffd", "").rstrip()
        yield {
            "type": "done",
            "story": story,
            "finish": finish,
            "tokens": new_tokens,
            "elapsed": round(elapsed, 2),
            "tps": round(new_tokens / elapsed, 2) if elapsed > 0 else 0.0,
            "words": len(story.split()),
            "checkpoint": name,
            "seed": int(req["seed"]),
        }


def _unwrap_checkpoint(state):
    """Mirror generate.py's checkpoint unwrapping."""
    if isinstance(state, dict) and "model" in state:
        cfg = state.get("config") or {}
        tok_meta = state.get("tokenizer")
        weights = state["model"]
    elif isinstance(state, dict) and "state_dict" in state:
        cfg = state.get("config") or {}
        tok_meta = state.get("tokenizer")
        weights = state["state_dict"]
    else:
        cfg, tok_meta, weights = {}, None, state
    if not isinstance(weights, dict):
        raise ValueError("Unrecognized checkpoint weights")
    for prefix in ("module.", "_orig_mod."):
        if weights and all(k.startswith(prefix) for k in weights):
            weights = {k[len(prefix) :]: v for k, v in weights.items()}
            break
    # cfg may carry step/val_loss at top level of the state dict.
    merged_cfg = dict(cfg or {})
    if isinstance(state, dict):
        for k in ("step", "val_loss", "best_val_loss", "best_step"):
            if state.get(k) is not None and merged_cfg.get(k) is None:
                merged_cfg[k] = state[k]
    return merged_cfg, tok_meta, weights


def _architecture(cfg, weights):
    if cfg:
        n_embd = int(cfg.get("n_embd", 640))
        n_layer = int(cfg.get("n_layer", 24))
        vocab = int(cfg.get("vocab_size", weights["word_pot.weight"].shape[0]))
        block = int(cfg.get("block_size", 512))
        n_head = int(cfg.get("n_head", 10))
        dropout = float(cfg.get("dropout", 0.15))
        return vocab, block, n_embd, n_layer, n_head, dropout
    n_embd = int(weights["word_pot.weight"].shape[1])
    vocab = int(weights["word_pot.weight"].shape[0])
    block = int(weights["spot_pot.weight"].shape[0])
    layer_ids = {int(k.split(".")[1]) for k in weights if k.startswith("blocks.")}
    n_layer = max(layer_ids) + 1 if layer_ids else 24
    n_head = n_embd // 64 if n_embd % 64 == 0 else 10
    return vocab, block, n_embd, n_layer, n_head, 0.0


def _write_meta_cache(path: Path, meta: dict) -> None:
    try:
        slim = {k: meta.get(k) for k in ("step", "val_loss", "params", "load_seconds")}
        path.with_suffix(".meta.json").write_text(json.dumps(slim), encoding="utf-8")
    except Exception:
        pass


ENGINE = StoryEngine()
