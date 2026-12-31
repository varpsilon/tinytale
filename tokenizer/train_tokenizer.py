"""Train the byte-level BPE tokenizer on the training split only."""

from pathlib import Path
import sys

# Allow `python3 tokenizer/train_tokenizer.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers

import config
from tokenizer import Tokenizer

TRAIN_FILE = Path("data/processed/train.txt")
VAL_FILE = Path("data/processed/val.txt")
TOKENIZER_JSON = Path("tokenizer/tokenizer.json")
VOCAB_META = Path(config.TOKENIZER_FILE)

EOS_TOKEN = "<|endoftext|>"


def main():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {TRAIN_FILE}")

    train_text = TRAIN_FILE.read_text(encoding="utf-8")
    val_text = VAL_FILE.read_text(encoding="utf-8") if VAL_FILE.exists() else ""
    if EOS_TOKEN not in train_text:
        raise ValueError(
            f"{TRAIN_FILE} has no {EOS_TOKEN} markers; re-run split_data.py first."
        )

    backend = HFTokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=config.VOCAB_SIZE,
        min_frequency=2,
        special_tokens=[EOS_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    # Keep the literal EOS marker out of merge learning: the separator is a
    # reserved special token, and each story is an independent document.
    train_parts = [part for part in train_text.split(EOS_TOKEN) if part]
    if not train_parts:
        raise ValueError("Training split has no text outside EOS markers.")
    backend.train_from_iterator(train_parts, trainer=trainer)
    # Ensure the EOS marker is registered as a special token for encoding.
    backend.add_special_tokens([EOS_TOKEN])

    TOKENIZER_JSON.parent.mkdir(parents=True, exist_ok=True)
    backend.save(str(TOKENIZER_JSON))

    tok = Tokenizer.from_bpe(TOKENIZER_JSON, eos_token=EOS_TOKEN)
    if len(tok) != config.VOCAB_SIZE:
        raise ValueError(
            f"Trained tokenizer has {len(tok)} tokens; config.VOCAB_SIZE is "
            f"{config.VOCAB_SIZE}. Adjust config.VOCAB_SIZE to match."
        )
    tok.save(VOCAB_META)

    if tok.encode(EOS_TOKEN) != [tok.eos_id]:
        raise ValueError("BPE tokenizer did not encode the EOS marker as EOS id.")
    marker_test = f"Once upon a time.{EOS_TOKEN}The end."
    marker_ids = tok.encode(marker_test)
    if marker_ids.count(tok.eos_id) != 1:
        raise ValueError("BPE tokenizer failed to isolate the EOS marker.")

    train_ids = tok.encode(train_text)
    val_ids = tok.encode(val_text) if val_text else []
    if tok.decode(train_ids) != train_text:
        raise ValueError("BPE tokenizer train round-trip mismatch.")
    if val_text and tok.decode(val_ids) != val_text:
        raise ValueError("BPE tokenizer validation round-trip mismatch.")
    expected_train_eos = train_text.count(EOS_TOKEN)
    expected_val_eos = val_text.count(EOS_TOKEN)
    train_eos = train_ids.count(tok.eos_id)
    val_eos = val_ids.count(tok.eos_id)
    if train_eos != expected_train_eos:
        raise ValueError(
            f"EOS count mismatch in train: {train_eos} != {expected_train_eos}"
        )
    if val_text and val_eos != expected_val_eos:
        raise ValueError(
            f"EOS count mismatch in val: {val_eos} != {expected_val_eos}"
        )

    print("BPE tokenizer trained!")
    print("-" * 35)
    print(f"Kind:       {tok.kind}")
    print(f"Vocab size: {len(tok)}")
    print(f"EOS id:     {tok.eos_id}")
    print(f"Saved to:   {VOCAB_META} (+ {TOKENIZER_JSON})")
    print(f"Train chars: {len(train_text):,} -> ids: {len(train_ids):,}")
    if val_text:
        print(f"Val chars:   {len(val_text):,} -> ids: {len(val_ids):,}")
    print(f"Train tokens/char: {len(train_ids) / len(train_text):.3f}")
    print(f"EOS tokens in train: {train_eos:,} (expected {expected_train_eos:,})")
    print(f"Train round trip: {tok.decode(train_ids) == train_text}")
    if val_text:
        print(f"Val round trip:   {tok.decode(val_ids) == val_text}")

    loaded = Tokenizer.load(VOCAB_META)
    if loaded.encode("Once upon a time") != tok.encode("Once upon a time"):
        raise ValueError("Saved BPE tokenizer failed load/encode check.")
    print(
        f"Load check: {loaded.encode('Once upon a time') == tok.encode('Once upon a time')}"
    )


if __name__ == "__main__":
    main()
