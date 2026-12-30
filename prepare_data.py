"""
Dataset preparation for TinyTale.

Seven English-language public-domain fairy-tale collections are cleaned and
combined:

  Grimm's Fairy Tales          (Grimm / Hunt / Olcott edition)
  Andersen's Fairy Tales       (Andersen)
  Aesop's Fables               (Aesop)
  English Fairy Tales          (Joseph Jacobs)
  The Fairy Book               (Dinah Maria Mulock Craik)
  Celtic Fairy Tales           (Joseph Jacobs)
  More English Fairy Tales     (Joseph Jacobs)

Cleaning pipeline (per book):
  1. strip BOM, normalize CRLF
  2. cut Project Gutenberg front/back matter via START/END markers
     (handles markers split across lines)
  3. cut book-specific front matter (title page, contents, preface) at an anchor
  4. cut book-specific back matter (transcriber notes, notes/references,
     illustration lists, publisher catalogues) at an anchor
  5. strip noise paragraphs: [Illustration: ...] captions (including wrapped
     captions), decorative star separators, standalone page numbers, footnote
     definitions and transcriber asides
  6. normalize typography: curly quotes -> ASCII, dashes -> hyphen, ligatures
     and accented Latin letters -> ASCII, drop markup / HTML / footnote markers
  7. collapse runs of spaces/blank lines and strip line edges
  8. segment each book into stories at detected story headings (or TOC titles)

Writes:
  data/processed/combined.txt  — cleaned, headed corpus
  data/processed/manifest.json — book/story character offsets used by split_data.py
"""

from pathlib import Path
import json
import re
import unicodedata

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# Original baseline (git HEAD data/processed/combined.txt) for the expansion report.
ORIGINAL_CHARS = 1_319_666

BOOKS = [
    {
        "file": "grimm.txt",
        "title": "Grimm's Fairy Tales",
        "start": r"^THE FROG-KING; OR, IRON HENRY$",
        "end": r"^Transcriber['’]s Notes",
        "start_occ": "first",
        "end_occ": "first",
        "segment": "allcaps",
    },
    {
        "file": "andersen.txt",
        "title": "Andersen's Fairy Tales",
        "start": r"^THE EMPEROR'S NEW CLOTHES$",
        "end": None,
        "start_occ": "first",
        "end_occ": None,
        "segment": "toc",
        "toc": {"start": r"^CONTENTS$", "mode": "indented", "skip": []},
    },
    {
        "file": "aesop.txt",
        "title": "Aesop's Fables",
        "start": r"^THE FOX AND THE GRAPES$",
        "end": r"^ILLUSTRATIONS$",
        "start_occ": "last",
        "end_occ": "first",
        "segment": "allcaps",
    },
    {
        "file": "english_fairy_tales.txt",
        "title": "English Fairy Tales",
        "start": r"^TOM TIT TOT$",
        "end": r"^THE ENGLISH FAIRY TALES\s*\n\s*ARE NOW CLOSED",
        "start_occ": "first",
        "end_occ": "first",
        "segment": "allcaps",
        "require_prev_punct": True,
    },
    {
        "file": "the_fairy_book.txt",
        "title": "The Fairy Book",
        "start": r"^THE\s*\n\s*SLEEPING BEAUTY IN THE WOOD",
        "end": r"^(?:THE END\.|BOOKS BY)\s*$",
        "start_occ": "first",
        "end_occ": "first",
        "segment": "toc",
        "toc": {"start": r"^CONTENTS\.$", "mode": "plain"},
    },
    {
        "file": "celtic_fairy_tales.txt",
        "title": "Celtic Fairy Tales",
        "start": r"^CONNLA AND THE FAIRY MAIDEN$",
        "end": r"^(?:MAN OR WOMAN BOY OR GIRL|NOTES AND REFERENCES)",
        "start_occ": "first",
        "end_occ": "first",
        "segment": "allcaps",
    },
    {
        "file": "more_english_fairy_tales.txt",
        "title": "More English Fairy Tales",
        "start": r"^The Pied Piper$",
        "end": r"^Notes and References$",
        "start_occ": "first",
        "end_occ": "first",
        "segment": "titlecase",
    },
]

START_MARKER = re.compile(
    r"\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*{3}",
    re.IGNORECASE | re.DOTALL,
)
END_MARKER = re.compile(
    r"\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*{3}",
    re.IGNORECASE | re.DOTALL,
)

ILLUSTRATION_RE = re.compile(
    r"^\[(?:Illustration|Illustrated|Image|Picture|Plate|Photograph|Figure)\b",
    re.IGNORECASE,
)
FOOTNOTE_PARA_RE = re.compile(r"^\[(?:\d{1,3}|Footnote\b|\*)\]", re.IGNORECASE)
PAGE_NUMBER_RE = re.compile(r"^[0-9]{1,4}\.?$|^[ivxlcdm]{1,5}\.$", re.IGNORECASE)
STAR_SEPARATOR_RE = re.compile(r"^[\s*]+$")
OTHER_SEPARATOR_RE = re.compile(r"^[\s\-=~_.]{3,}$")

CHAR_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2010": "-",
        "\u2011": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\ufeff": "",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\u2060": "",
        "\u00ad": "",
        "\ufb01": "fi",
        "\ufb02": "fl",
    }
)
SPECIAL_LATIN = str.maketrans(
    {
        "Æ": "AE",
        "æ": "ae",
        "Œ": "OE",
        "œ": "oe",
        "ß": "ss",
        "Ø": "O",
        "ø": "o",
        "Ł": "L",
        "ł": "l",
        "Đ": "D",
        "đ": "d",
        "Ð": "D",
        "ð": "d",
        "Þ": "Th",
        "þ": "th",
        "İ": "I",
        "ı": "i",
    }
)

FOOTNOTE_MARK_RE = re.compile(r"\[\*\]|\[\d{1,2}\]")
EMPTY_BRACKETS_RE = re.compile(r"\[\s*\]")
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>\n]{0,40}>")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
MIN_SEGMENT_CHARS = 180


def read_book(path):
    return path.read_text(encoding="utf-8")


def cut_gutenberg_markers(text):
    """Cut everything outside the START/END Gutenberg markers."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    start = START_MARKER.search(text)
    end = END_MARKER.search(text)
    if not start:
        raise ValueError("Could not find START marker.")
    if not end or end.start() <= start.end():
        raise ValueError("Could not find END marker.")
    return text[start.end():end.start()]


def cut_front_matter(text, regex, occurrence="first"):
    matches = list(re.finditer(regex, text, re.MULTILINE))
    if not matches:
        raise ValueError(f"No start-anchor match: {regex!r}")
    m = matches[0 if occurrence == "first" else -1]
    return text[m.start():]


def cut_back_matter(text, regex):
    matches = list(re.finditer(regex, text, re.MULTILINE))
    if not matches:
        raise ValueError(f"No end-anchor match: {regex!r}")
    return text[:matches[0].start()]


def parse_toc_titles(marker_body, toc_cfg):
    """Extract story titles from a raw TOC block before front matter is cut."""
    lines = marker_body.splitlines()
    start_re = re.compile(toc_cfg["start"], re.MULTILINE)
    start_idx = None
    for i, line in enumerate(lines):
        if start_re.match(line.strip()):
            start_idx = i
            break
    if start_idx is None:
        raise ValueError(f"TOC start not found: {toc_cfg['start']!r}")

    entries = []
    skip = set(toc_cfg.get("skip", ["Preface"]))
    for line in lines[start_idx + 1:]:
        stripped = line.strip()
        if not stripped:
            continue
        if toc_cfg["mode"] == "plain":
            if STAR_SEPARATOR_RE.match(stripped):
                break
            entries.append(stripped)
        else:  # indented TOC block (Arabian Nights / Japanese Fairy Tales)
            if not line[0].isspace():
                break
            if stripped in skip:
                continue
            if entries and (stripped[0].islower() or entries[-1].endswith(",")):
                entries[-1] = entries[-1] + " " + stripped
            else:
                entries.append(stripped)
    return entries


def _first_nonempty(paragraph):
    for line in paragraph.splitlines():
        if line.strip():
            return line.strip()
    return ""


def strip_noise_paragraphs(text):
    """Drop illustration/footnote/separator/page-number paragraphs."""
    paragraphs = text.split("\n\n")
    kept, removed = [], 0
    for paragraph in paragraphs:
        first = _first_nonempty(paragraph)
        if not first:
            continue  # pure whitespace paragraph — safe to drop
        if ILLUSTRATION_RE.match(first):
            removed += 1
            continue
        if FOOTNOTE_PARA_RE.match(first):
            removed += 1
            continue
        if STAR_SEPARATOR_RE.match(first) or OTHER_SEPARATOR_RE.match(
            paragraph.strip()
        ):
            removed += 1
            continue
        p_stripped = paragraph.strip()
        if len(p_stripped) <= 6 and PAGE_NUMBER_RE.match(p_stripped):
            removed += 1
            continue
        kept.append(paragraph)
    return "\n\n".join(kept), removed


def normalize_typography(text):
    text = text.translate(CHAR_MAP).translate(SPECIAL_LATIN)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    # Strip markup / footnote markers / HTML and non-prose emphasis characters.
    text = FOOTNOTE_MARK_RE.sub("", text)
    text = EMPTY_BRACKETS_RE.sub("", text)
    text = HTML_TAG_RE.sub("", text)
    text = text.replace("_", "").replace("*", "")
    return text


def collapse_whitespace(text):
    lines = [MULTI_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def count_words(text):
    return len(text.split())


def _line_offsets(lines):
    offsets = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    return offsets


def _merge_small_segments(content, segments):
    """Merge very short segments into their predecessor (false-positive headings)."""
    if len(segments) <= 1:
        return segments
    merged = []
    for seg in segments:
        if merged and (seg["end"] - seg["start"]) < MIN_SEGMENT_CHARS:
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(dict(seg))
    # If the first segment itself is tiny, fold it into the next one.
    if len(merged) > 1 and (merged[0]["end"] - merged[0]["start"]) < MIN_SEGMENT_CHARS:
        merged[1]["start"] = merged[0]["start"]
        merged[1]["title"] = merged[0]["title"]
        merged.pop(0)
    return merged


def _prev_nonempty_line(lines, i):
    j = i - 1
    while j >= 0:
        if lines[j].strip():
            return lines[j].strip()
        j -= 1
    return ""


def segment_by_headings(content, require_prev_punct=False):
    lines = content.split("\n")
    offsets = _line_offsets(lines)
    bounds = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not (2 <= len(s) <= 100):
            continue
        if not re.search(r"[A-Za-z]", s):
            continue
        if i > 0 and lines[i - 1].strip():
            continue
        if i + 1 < len(lines) and lines[i + 1].strip():
            continue
        if s.startswith(('"', "'")):
            continue
        letters = [c for c in s if c.isalpha()]
        if len(letters) < 2:
            continue
        if sum(c.isupper() for c in letters) / len(letters) < 0.85:
            continue
        if s.endswith((",", ";", ":")):
            continue
        if re.fullmatch(r"[IVXLCDM. ]+", s):
            continue
        if s.upper() in {"THE END", "THE END.", "ILLUSTRATIONS", "CONTENTS"}:
            continue
        if require_prev_punct:
            prev = _prev_nonempty_line(lines, i)
            if prev and prev[-1] not in ".?!'\"”’)]":
                continue
        bounds.append((offsets[i], s))

    deduped = []
    for pos, title in bounds:
        if not deduped or pos > deduped[-1][0]:
            deduped.append((pos, title))
    if not deduped:
        return [{"title": "Story", "start": 0, "end": len(content)}]

    segments = []
    if deduped[0][0] > 0:
        prefix = content[:deduped[0][0]]
        if prefix.strip():
            segments.append({"title": "Opening", "start": 0, "end": deduped[0][0]})
    for j, (pos, title) in enumerate(deduped):
        end = deduped[j + 1][0] if j + 1 < len(deduped) else len(content)
        segments.append({"title": title, "start": pos, "end": end})
    segments = _merge_small_segments(content, segments)
    return segments


def segment_by_titlecase(content):
    """Detect standalone Title Case story headings (More English Fairy Tales)."""
    lines = content.split("\n")
    offsets = _line_offsets(lines)
    bounds = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not (2 <= len(s) <= 80):
            continue
        if not re.search(r"[A-Za-z]", s):
            continue
        if i > 0 and lines[i - 1].strip():
            continue
        if i + 1 < len(lines) and lines[i + 1].strip():
            continue
        if s.startswith(('"', "'", "_", "[")) or s.startswith("Of "):
            continue
        if '"' in s or "--" in s:
            continue
        if s.endswith((".", ":", ";", ",")):
            continue
        if s.endswith(("?", "!")) and len(s.split()) > 1:
            continue
        words = s.split()
        if len(words) > 12 or not s[0].isupper():
            continue
        upper_words = sum(1 for w in words if w[0].isupper())
        if upper_words / len(words) < 0.5:
            continue
        bounds.append((offsets[i], s))

    deduped = []
    for pos, title in bounds:
        if not deduped or pos > deduped[-1][0]:
            deduped.append((pos, title))
    if not deduped:
        return [{"title": "Story", "start": 0, "end": len(content)}]

    segments = []
    if deduped[0][0] > 0:
        prefix = content[:deduped[0][0]]
        if prefix.strip():
            segments.append({"title": "Opening", "start": 0, "end": deduped[0][0]})
    for j, (pos, title) in enumerate(deduped):
        end = deduped[j + 1][0] if j + 1 < len(deduped) else len(content)
        segments.append({"title": title, "start": pos, "end": end})
    return _merge_small_segments(content, segments)


def _title_norm(text):
    return "".join(ch.lower() for ch in text if ch.isalnum())


def _find_seq_at_line_start(norm, orig_indices, content, needle, cursor):
    pos = norm.find(needle, cursor)
    while pos != -1:
        orig = orig_indices[pos]
        line_start = content.rfind("\n", 0, orig) + 1
        if content[line_start:orig].strip() == "":
            return pos, line_start
        pos = norm.find(needle, pos + 1)
    return -1, -1


def segment_by_toc(content, toc_titles, match="sequential"):
    lines = content.split("\n")
    offsets = _line_offsets(lines)
    line_lookup = {}
    for i, line in enumerate(lines):
        lnorm = _title_norm(line)
        if lnorm:
            line_lookup.setdefault(lnorm, []).append(offsets[i])

    marks = []
    used_offsets = set()
    missing = []

    if match == "line":
        for title in toc_titles:
            tnorm = _title_norm(title)
            if not tnorm:
                continue
            found = None
            for off in line_lookup.get(tnorm, []):
                if off not in used_offsets:
                    found = off
                    break
            if found is None:
                # TOC/body spelling drift: match a line starting with the first
                # four normalized words.
                words = re.findall(r"[A-Za-z0-9]+", title)
                prefix = "".join(w.lower() for w in words[:4])
                if prefix:
                    for i, line in enumerate(lines):
                        lnorm = _title_norm(line)
                        if (
                            lnorm.startswith(prefix)
                            and offsets[i] not in used_offsets
                        ):
                            found = offsets[i]
                            break
            if found is None:
                missing.append(title)
                continue
            used_offsets.add(found)
            marks.append((found, title))
        marks.sort(key=lambda item: item[0])
    else:
        norm_chars, orig_indices = [], []
        for i, ch in enumerate(content):
            if ch.isalnum():
                norm_chars.append(ch.lower())
                orig_indices.append(i)
        norm = "".join(norm_chars)
        cursor = 0
        for title in toc_titles:
            tnorm = _title_norm(title)
            if not tnorm:
                continue
            pos, found = _find_seq_at_line_start(
                norm, orig_indices, content, tnorm, cursor
            )
            if pos == -1:
                # TOC/body spelling drift (e.g. "LOOKS" vs "LOCKS"): fall back
                # to the first four words of the title.
                words = re.findall(r"[A-Za-z0-9]+", title)
                prefix = "".join(w.lower() for w in words[:4])
                if prefix and prefix != tnorm:
                    pos, found = _find_seq_at_line_start(
                        norm, orig_indices, content, prefix, cursor
                    )
                    if pos != -1:
                        cursor = pos + len(prefix)
            else:
                cursor = pos + len(tnorm)
            if found == -1:
                missing.append(title)
                continue
            marks.append((found, title))

    if missing:
        print(f"    [warn] TOC titles not matched in body: {missing}")

    if not marks:
        return [{"title": "Story", "start": 0, "end": len(content)}], 0

    # Deduplicate identical offsets and keep body order.
    deduped = []
    seen = set()
    for pos, title in sorted(marks, key=lambda item: item[0]):
        if pos in seen:
            continue
        seen.add(pos)
        deduped.append((pos, title))
    marks = deduped

    segments = []
    if marks[0][0] > 0:
        prefix = content[:marks[0][0]]
        if prefix.strip():
            segments.append({"title": "Opening", "start": 0, "end": marks[0][0]})
    for j, (pos, title) in enumerate(marks):
        end = marks[j + 1][0] if j + 1 < len(marks) else len(content)
        segments.append({"title": title, "start": pos, "end": end})
    segments = _merge_small_segments(content, segments)
    return segments, len(marks)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    combined = ""
    manifest_books = []
    total_words = 0
    total_noise = 0
    total_stories = 0

    print("Preparing dataset:")
    for meta in BOOKS:
        path = RAW_DIR / meta["file"]
        if not path.exists():
            raise FileNotFoundError(f"Missing raw book: {path}")

        raw_text = read_book(path)
        marker_body = cut_gutenberg_markers(raw_text)
        toc_titles = None
        if meta["segment"] == "toc":
            toc_titles = parse_toc_titles(marker_body, meta["toc"])

        content = cut_front_matter(
            marker_body, meta["start"], meta.get("start_occ", "first")
        )
        if meta.get("end"):
            content = cut_back_matter(content, meta["end"])

        content, n_noise = strip_noise_paragraphs(content)
        content = normalize_typography(content)
        content = collapse_whitespace(content)
        if not content:
            raise ValueError(f"Cleaned content is empty for {meta['file']}")

        if meta["segment"] == "toc":
            segments, _ = segment_by_toc(
                content, toc_titles, match=meta["toc"].get("match", "sequential")
            )
        elif meta["segment"] == "titlecase":
            segments = segment_by_titlecase(content)
        else:
            segments = segment_by_headings(
                content,
                require_prev_punct=meta.get("require_prev_punct", False),
            )

        # Validate segment coverage.
        if segments[0]["start"] != 0 or segments[-1]["end"] != len(content):
            raise AssertionError(f"Segments do not cover content for {meta['file']}")
        for a, b in zip(segments, segments[1:]):
            if a["end"] != b["start"]:
                raise AssertionError(f"Gap/overlap in segments for {meta['file']}")

        if combined:
            combined += "\n\n"
        combined += meta["title"] + "\n\n"
        content_base = len(combined)
        combined += content

        stories = []
        for seg in segments:
            stories.append(
                {
                    "title": seg["title"],
                    "start": content_base + seg["start"],
                    "end": content_base + seg["end"],
                }
            )
        manifest_books.append(
            {
                "file": meta["file"],
                "title": meta["title"],
                "chars": len(content),
                "words": count_words(content),
                "stories": stories,
            }
        )

        total_words += count_words(content)
        total_noise += n_noise
        total_stories += len(stories)
        print(
            f"  [OK] {meta['title']:<32} {len(content):>9,} chars | "
            f"{count_words(content):>7,} words | {len(stories):>3} stories | "
            f"noise removed: {n_noise}"
        )

    combined = combined.rstrip() + "\n"
    output_path = PROCESSED_DIR / "combined.txt"
    output_path.write_text(combined, encoding="utf-8")

    # Verify manifest offsets point at valid slices.
    for book in manifest_books:
        for story in book["stories"]:
            if not (0 <= story["start"] < story["end"] <= len(combined)):
                raise AssertionError(f"Bad offsets for {book['title']} / {story['title']}")

    manifest = {
        "total_chars": len(combined),
        "total_words": total_words,
        "stories": total_stories,
        "books": manifest_books,
    }
    manifest_path = PROCESSED_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n----------------------------")
    print("DATASET PREPARATION COMPLETE")
    print("----------------------------")
    print(f"Books:                  {len(manifest_books)}")
    print(f"Stories:                {total_stories:,}")
    print(f"Total words:            {total_words:,}")
    print(f"Total chars:            {len(combined):,}")
    print(f"Original chars:         {ORIGINAL_CHARS:,}")
    print(f"Expansion:              {len(combined) / ORIGINAL_CHARS:.2f}x")
    print(f"Noise paragraphs removed: {total_noise:,}")
    print(f"Saved:                  {output_path}")
    print(f"Manifest:               {manifest_path}")


if __name__ == "__main__":
    main()
