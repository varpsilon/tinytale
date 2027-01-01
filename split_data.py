"""
Story-aware 90/10 train/validation split for TinyTale.

Reads data/processed/combined.txt and data/processed/manifest.json (written by
prepare_corpus.py / prepare_data.py) and holds out whole stories so validation never cuts through a
story or word:

- Anthologies/collections: a deterministic shuffled subset of whole stories,
  balanced to about 10% of each book's characters.
- Novels/chapter books: a contiguous suffix of whole chapters near 10% of the
  book (a clean held-out ending, not chapters scattered through the plot).

The per-book `kind` field in data/processed/manifest.json drives the choice;
NOVEL_FILES is kept only as a legacy fallback for older manifests without it.

Each story is written as its own document separated by the <|endoftext|>
marker so the byte-level BPE tokenizer can reserve an explicit EOS token and
the language model learns where stories end.
"""

from pathlib import Path
import gzip
import json
import random

SOURCE_FILE = Path("data/processed/combined.txt")
SOURCE_GZ = Path("data/processed/combined.txt.gz")
MANIFEST_FILE = Path("data/processed/manifest.json")
OUTPUT_DIR = Path("data/processed")

VAL_FRACTION = 0.10
SEED = 42
EOS_MARKER = "<|endoftext|>"
DOC_SEPARATOR = f"\n\n{EOS_MARKER}\n\n"

# Legacy fallback for old manifests that lack a per-book `kind` field.
# Narrative books with a single continuous story arc: hold out a contiguous
# suffix of chapters so validation is a coherent piece of the novel.
NOVEL_FILES = {
    "alice.txt",
    "looking_glass.txt",
    "anne_gables.txt",
    "black_beauty.txt",
    "gulliver.txt",
    "jungle_book.txt",
    "second_jungle.txt",
    "lilith.txt",
    "little_women.txt",
    "peter_pan.txt",
    "phantastes.txt",
    "princess_curdie.txt",
    "princess_goblin.txt",
    "robinson.txt",
    "secret_garden.txt",
    "treasure_island.txt",
    "water_babies.txt",
    "wind_willows.txt",
    "winnie.txt",
    "wizard_oz.txt",
}


def select_val_stories(stories, rng):
    """Pick a deterministic, shuffled whole-story subset near VAL_FRACTION."""
    n = len(stories)
    if n <= 1:
        return set()
    sizes = [s["end"] - s["start"] for s in stories]
    target = sum(sizes) * VAL_FRACTION
    remaining = list(range(n))
    rng.shuffle(remaining)
    selected = set()
    current = 0

    while remaining and len(selected) < n - 1:
        best_idx = None
        best_score = None
        for idx in remaining:
            new_total = current + sizes[idx]
            if new_total > target * 1.20:
                continue
            score = abs(target - new_total)
            if best_score is None or score < best_score:
                best_score = score
                best_idx = idx
        if best_idx is None:
            break
        if abs(target - (current + sizes[best_idx])) >= abs(target - current):
            break
        selected.add(best_idx)
        current += sizes[best_idx]
        remaining.remove(best_idx)

    if not selected:
        selected.add(min(range(n), key=lambda i: sizes[i]))
    return selected


def select_val_suffix(stories):
    """Hold out a contiguous suffix of whole chapters nearest the val target."""
    n = len(stories)
    if n <= 1:
        return set()
    sizes = [s["end"] - s["start"] for s in stories]
    target = sum(sizes) * VAL_FRACTION
    best_k = 1
    best_diff = None
    cumulative = 0
    for k in range(1, n):  # never hold out the entire book
        cumulative += sizes[n - k]
        diff = abs(cumulative - target)
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_k = k
    return set(range(n - best_k, n))


def build_split_text(docs):
    """Join whole-story documents with explicit EOS separators."""
    if not docs:
        return ""
    return DOC_SEPARATOR.join(docs) + DOC_SEPARATOR


def main():
    source = SOURCE_FILE
    if not source.exists() and SOURCE_GZ.exists():
        source = SOURCE_GZ
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE_FILE} (or .gz)")
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Story manifest not found: {MANIFEST_FILE} (run prepare_corpus.py first)"
        )

    if source.suffix == ".gz":
        with gzip.open(source, "rt", encoding="utf-8") as f:
            text = f.read()
    else:
        text = source.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("Dataset is empty")
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    if manifest.get("total_chars") != len(text):
        raise ValueError(
            "manifest.json does not match combined.txt(.gz); "
            "re-run prepare_corpus.py"
        )

    train_docs, val_docs = [], []
    per_book = []
    total_stories = 0
    val_stories_total = 0
    novel_books = 0

    for book_idx, book in enumerate(manifest["books"]):
        stories = book["stories"]
        kind = book.get("kind")
        is_novel = (
            kind == "novel"
            if kind in ("novel", "collection")
            else book["file"] in NOVEL_FILES
        )
        if is_novel:
            novel_books += 1
            val_idx = select_val_suffix(stories)
            method = "suffix"
        else:
            rng = random.Random(SEED + book_idx)
            val_idx = select_val_stories(stories, rng)
            method = "seed"
        total_stories += len(stories)
        val_stories_total += len(val_idx)

        val_chars = sum(stories[i]["end"] - stories[i]["start"] for i in val_idx)
        book_chars = sum(s["end"] - s["start"] for s in stories)
        per_book.append(
            (
                book["title"],
                len(stories),
                len(val_idx),
                book_chars,
                val_chars,
                method,
                kind if kind in ("novel", "collection") else (
                    "novel" if is_novel else "collection"
                ),
            )
        )

        for selected, docs in ((False, train_docs), (True, val_docs)):
            chosen = [
                stories[i]
                for i in range(len(stories))
                if (i in val_idx) == selected
            ]
            for story in chosen:
                chunk = text[story["start"]:story["end"]].strip()
                if chunk:
                    docs.append(chunk)

    train_text = build_split_text(train_docs)
    val_text = build_split_text(val_docs)
    if not train_docs or not val_docs:
        raise ValueError("Train or validation split is empty")
    if EOS_MARKER in text:
        raise ValueError("Source corpus already contains the EOS marker.")

    train_path = OUTPUT_DIR / "train.txt"
    val_path = OUTPUT_DIR / "val.txt"
    train_path.write_text(train_text, encoding="utf-8")
    val_path.write_text(val_text, encoding="utf-8")
    (OUTPUT_DIR / "train.txt.gz").write_bytes(
        gzip.compress(train_text.encode("utf-8"), compresslevel=9, mtime=0)
    )
    (OUTPUT_DIR / "val.txt.gz").write_bytes(
        gzip.compress(val_text.encode("utf-8"), compresslevel=9, mtime=0)
    )

    split_meta = {
        "val_fraction_target": VAL_FRACTION,
        "seed": SEED,
        "eos_marker": EOS_MARKER,
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "novel_books": novel_books,
        "books": [
            {
                "title": title,
                "stories": n_stories,
                "val_stories": n_val,
                "kind": kind,
                "chars": book_chars,
                "val_chars": book_val_chars,
                "val_method": method,
            }
            for title, n_stories, n_val, book_chars, book_val_chars, method, kind
            in per_book
        ],
    }
    (OUTPUT_DIR / "split_manifest.json").write_text(
        json.dumps(split_meta, indent=2), encoding="utf-8"
    )

    total_split = len(train_text) + len(val_text)
    print("Story-aware dataset splitting completed!")
    print("-" * 52)
    for title, n_stories, n_val, book_chars, val_chars, method, kind in per_book:
        ratio = val_chars / book_chars * 100 if book_chars else 0
        print(
            f"  {title[:32]:<32} stories {n_stories:>3} | val {n_val:>2} "
            f"| val chars {ratio:5.1f}% | {method}"
        )
    print("-" * 52)
    print(f"Total stories:         {total_stories:,}")
    print(f"Validation stories:    {val_stories_total:,}")
    print(f"Combined characters:   {len(text):,}")
    print(f"Training stories/docs: {len(train_docs):,}")
    print(f"Validation stories:    {len(val_docs):,}")
    print(f"Training characters:   {len(train_text):,}")
    print(f"Validation characters: {len(val_text):,}")
    print(f"Training percentage:   {len(train_text) / total_split * 100:.2f}%")
    print(f"Validation percentage: {len(val_text) / total_split * 100:.2f}%")
    print(f"EOS separators:        {EOS_MARKER!r}")
    print("\nSaved files:")
    print(f"  {train_path}")
    print(f"  {val_path}")
    print(f"  {OUTPUT_DIR / 'split_manifest.json'}")


if __name__ == "__main__":
    main()
