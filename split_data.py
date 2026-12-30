"""
Story-aware 90/10 train/validation split for TinyTale.

Reads data/processed/combined.txt and data/processed/manifest.json (written by
prepare_data.py) and holds out whole stories, balanced per book (~10% of each
book's characters), so validation never cuts through a story or word.
"""

from pathlib import Path
import json
import random

SOURCE_FILE = Path("data/processed/combined.txt")
MANIFEST_FILE = Path("data/processed/manifest.json")
OUTPUT_DIR = Path("data/processed")

VAL_FRACTION = 0.10
SEED = 42


def select_val_stories(stories, rng):
    """Pick a deterministic, shuffled subset of stories near VAL_FRACTION."""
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


def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE_FILE}")
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Story manifest not found: {MANIFEST_FILE} (run prepare_data.py first)"
        )

    text = SOURCE_FILE.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("Dataset is empty")
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    if manifest.get("total_chars") != len(text):
        raise ValueError(
            "manifest.json does not match combined.txt; re-run prepare_data.py"
        )

    train_blocks, val_blocks = [], []
    per_book = []
    total_stories = 0
    val_stories_total = 0

    for book_idx, book in enumerate(manifest["books"]):
        stories = book["stories"]
        rng = random.Random(SEED + book_idx)
        val_idx = select_val_stories(stories, rng)
        total_stories += len(stories)
        val_stories_total += len(val_idx)

        val_chars = sum(stories[i]["end"] - stories[i]["start"] for i in val_idx)
        book_chars = sum(s["end"] - s["start"] for s in stories)
        per_book.append(
            (book["title"], len(stories), len(val_idx), book_chars, val_chars)
        )

        for selected, blocks in ((False, train_blocks), (True, val_blocks)):
            chosen = [
                stories[i]
                for i in range(len(stories))
                if (i in val_idx) == selected
            ]
            if not chosen:
                continue
            chunks = [text[s["start"]:s["end"]].strip() for s in chosen]
            chunks = [c for c in chunks if c]
            if chunks:
                blocks.append(book["title"] + "\n\n" + "\n\n".join(chunks))

    train_text = "\n\n".join(train_blocks).rstrip() + "\n"
    val_text = "\n\n".join(val_blocks).rstrip() + "\n"
    if not train_text.strip() or not val_text.strip():
        raise ValueError("Train or validation split is empty")

    train_path = OUTPUT_DIR / "train.txt"
    val_path = OUTPUT_DIR / "val.txt"
    train_path.write_text(train_text, encoding="utf-8")
    val_path.write_text(val_text, encoding="utf-8")

    total_split = len(train_text) + len(val_text)
    print("Story-aware dataset splitting completed!")
    print("-" * 44)
    for title, n_stories, n_val, book_chars, val_chars in per_book:
        ratio = val_chars / book_chars * 100 if book_chars else 0
        print(
            f"  {title:<30} stories {n_stories:>3} | val {n_val:>2} "
            f"| val chars {ratio:5.1f}%"
        )
    print("-" * 44)
    print(f"Total stories:         {total_stories:,}")
    print(f"Validation stories:    {val_stories_total:,}")
    print(f"Combined characters:   {len(text):,}")
    print(f"Training characters:   {len(train_text):,}")
    print(f"Validation characters: {len(val_text):,}")
    print(f"Training percentage:   {len(train_text) / total_split * 100:.2f}%")
    print(f"Validation percentage: {len(val_text) / total_split * 100:.2f}%")
    print("\nSaved files:")
    print(f"  {train_path}")
    print(f"  {val_path}")


if __name__ == "__main__":
    main()
