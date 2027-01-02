"""Unified tokenizer wrapper for TinyTale.

Supports both the new byte-level BPE tokenizer (HuggingFace ``tokenizers``)
and the legacy character tokenizer (a JSON list of characters).
"""

import json
from pathlib import Path

UNK = "<unk>"
DEFAULT_EOS = "<|endoftext|>"


class Tokenizer:
    def __init__(self, kind="char", eos_token=None, eos_id=None):
        self.kind = kind
        self.chars = []
        self.char_to_id = {}
        self._bpe = None
        self.eos_token = eos_token
        self.eos_id = eos_id
        self._vocab_size = 0

    # ---- legacy character tokenizer -------------------------------------
    def build(self, text):
        self.kind = "char"
        self.chars = [UNK] + sorted(set(text))
        self.char_to_id = {}
        for i, ch in enumerate(self.chars):
            self.char_to_id[ch] = i
        self._vocab_size = len(self.chars)
        self.eos_token = None
        self.eos_id = None

    # ---- byte-level BPE --------------------------------------------------
    @classmethod
    def from_bpe(cls, tokenizer_file, eos_token=DEFAULT_EOS):
        from tokenizers import Tokenizer as HFTokenizer

        backend = HFTokenizer.from_file(str(tokenizer_file))
        # tokenizers >= 1.0 moved encode/decode/vocab methods behind
        # Tokenizer.compile(); older releases expose them directly.
        if not hasattr(backend, "token_to_id") and hasattr(backend, "compile"):
            backend = backend.compile()
        eos_id = backend.token_to_id(eos_token)
        if eos_id is None:
            raise ValueError(
                f"BPE tokenizer {tokenizer_file} has no special token {eos_token!r}"
            )
        tok = cls(kind="bpe", eos_token=eos_token, eos_id=eos_id)
        tok._bpe = backend
        tok._vocab_size = backend.get_vocab_size(with_added_tokens=True)
        return tok

    def encode(self, text):
        if self.kind == "bpe":
            # Explicitly split on the EOS marker so corpus separators always
            # become the reserved special token, regardless of tokenizer
            # backend special-token matching behavior.
            if self.eos_token and self.eos_token in text:
                parts = text.split(self.eos_token)
                ids = []
                for i, part in enumerate(parts):
                    if part:
                        ids.extend(self._bpe.encode(part, add_special_tokens=False).ids)
                    if i < len(parts) - 1:
                        ids.append(self.eos_id)
                return ids
            return self._bpe.encode(text, add_special_tokens=False).ids
        ids = []
        for ch in text:
            ids.append(self.char_to_id.get(ch, 0))
        return ids

    def decode(self, ids):
        if self.kind == "bpe":
            # Keep the EOS marker visible so encode/decode round-trips and the
            # trainer can validate the special token stream.
            ids = list(ids)
            if self.eos_id is None:
                return self._bpe.decode(ids, skip_special_tokens=False)
            parts = []
            run = []
            for i in ids:
                if i == self.eos_id:
                    if run:
                        parts.append(self._bpe.decode(run, skip_special_tokens=False))
                        run = []
                    parts.append(self.eos_token)
                else:
                    run.append(i)
            if run:
                parts.append(self._bpe.decode(run, skip_special_tokens=False))
            return "".join(parts)
        return "".join(self.chars[i] if 0 <= i < len(self.chars) else UNK for i in ids)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.kind == "bpe":
            meta = {
                "kind": "bpe",
                "tokenizer_file": "tokenizer.json",
                "vocab_size": self._vocab_size,
                "eos_token": self.eos_token,
                "eos_id": self.eos_id,
            }
            path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        else:
            path.write_text(
                json.dumps(self.chars, ensure_ascii=False), encoding="utf-8"
            )

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            tok = cls(kind="char")
            tok.chars = data
            tok.char_to_id = {ch: i for i, ch in enumerate(data)}
            tok._vocab_size = len(data)
            return tok
        if isinstance(data, dict) and (
            data.get("kind") == "bpe" or "tokenizer_file" in data
        ):
            tok_file = Path(data["tokenizer_file"])
            if not tok_file.is_absolute():
                tok_file = path.parent / tok_file
            tok = cls.from_bpe(tok_file, data.get("eos_token", DEFAULT_EOS))
            expected = data.get("vocab_size")
            if expected is not None and len(tok) != int(expected):
                raise ValueError(
                    f"Tokenizer metadata mismatch: expected {expected}, got {len(tok)}"
                )
            return tok
        raise ValueError(f"Unrecognized tokenizer file format: {path}")

    def __len__(self):
        if self.kind == "bpe":
            return self._vocab_size
        return len(self.chars)
