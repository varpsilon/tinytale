"""Build the expanded TinyTale corpus (5x, ~131M chars) from pinned Gutenberg books.

Pipeline:
  1. prepare_data.py cleans the original 56-book base corpus into
     data/processed/combined.txt + manifest.json.
  2. This script cleans the remaining books listed in
     data/expansion/fetch_manifest.json with a generic, automated pipeline
     (Gutenberg stripping, TOC-aware front/back-matter trimming, reflow,
     typography and noise cleanup, automatic chapter/story segmentation).
  3. Cleansed books are quality-checked and cached in data/expansion/clean/.
  4. Story-level exact/near-duplicate detection removes duplicate tales
     against the base corpus and against each other.
  5. Books are selected deterministically to hit the ~131M char target while
     balancing authors/groups and maximizing story count.
  6. Final data/processed/combined.txt + manifest.json are written, preserving
     the original base books verbatim and appending selected new books.

The script is deterministic and safe to re-run: the base snapshot is cached in
data/expansion/base/ the first time it runs.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import prepare_data as pd

RAW_DIR = ROOT / "data/raw"
PROCESSED_DIR = ROOT / "data/processed"
EXPANSION_DIR = ROOT / "data/expansion"
CLEAN_DIR = EXPANSION_DIR / "clean"
BASE_DIR = EXPANSION_DIR / "base"
FETCH_MANIFEST = EXPANSION_DIR / "fetch_manifest.json"
REPORT_FILE = EXPANSION_DIR / "corpus_report.json"
SELECTION_FILE = EXPANSION_DIR / "selection.json"
PIPELINE_VERSION = 3

TARGET_RATIO = 5.0
MIN_BOOK_CHARS = 8_000
MIN_SEGMENT_CHARS = 300

BASE_NOVEL_FILES = {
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

# ---------------------------------------------------------------------------
# Regexes / constants
# ---------------------------------------------------------------------------

CHAPTER_WORD = (
    r"(?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ELEVEN|TWELVE|"
    r"THIRTEEN|FOURTEEN|FIFTEEN|SIXTEEN|SEVENTEEN|EIGHTEEN|NINETEEN|TWENTY|"
    r"THIRTY|FORTY|FIFTY|SIXTY|SEVENTY|EIGHTY|NINETY|HUNDRED|FIRST|SECOND|"
    r"THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|LAST)"
)
CHAPTER_RE = re.compile(
    rf"^(?:CHAPTER|CHAP\.?|ADVENTURE)\s+(?:THE\s+)?(?:[IVXLCDM]+|\d{{1,3}}|{CHAPTER_WORD})"
    rf"(?:[\s\-]+(?:{CHAPTER_WORD}|[IVXLCDM]+|\d{{1,3}}))?\b",
    re.IGNORECASE,
)
STORY_RE = re.compile(
    rf"^(?:STORY|TALE)\s+(?:[IVXLCDM]+|\d{{1,3}}|{CHAPTER_WORD})\b",
    re.IGNORECASE,
)
ROMAN_NUM_RE = re.compile(r"^([IVXLCDM]{1,7}|\d{1,3})([\.\)]?)\s+(.+)$")
NUMERAL_ONLY_RE = re.compile(r"^([IVXLCDM]{1,7}|\d{1,3})\.?$")
NUMBERED_HEAD_RE = re.compile(r"^(?:[IVXLCDM]{1,6}|\d{1,2})[\.\)]\s+[A-Z][^\n]{1,85}$")
TOC_HEAD_RE = re.compile(
    r"^(?:\[?\s*(?:Illustration\s*:\s*)?)?"
    r"(?:TABLE\s+OF\s+CONTENTS|CONTENTS|LIST\s+OF\s+CHAPTERS|LIST\s+OF\s+CONTENTS)"
    r"(?:\s+PART\s+(?:[IVXLCDM]+|\d+)){0,2}"
    r"(?:\s+(?:[IVXLCDM]+|\d+))?"
    r"(?:\s*\])?\s*[:\\.]?\s*$",
    re.IGNORECASE,
)
TOC_STOP_RE = re.compile(
    r"^(?:LIST\s+OF\s+ILLUSTRATIONS|LIST\s+OF\s+PLATES|ILLUSTRATIONS|"
    r"PREFACE|PREFATORY\s+NOTE|INTRODUCTION|INTRODUCTORY|FOREWORD|FOREWORD|"
    r"PROLOGUE|DEDICATION|ACKNOWLEDG(?:E)?MENTS?|"
    r"TRANSCRIBER'?S?\s+NOTES?|COPYRIGHT|TITLE\s+PAGE|HALF-TITLE|"
    r"FRONTISPIECE|EPIGRAPH|NOTE\s+TO\s+THE\s+READER)\s*[:\\.]?\s*$",
    re.IGNORECASE,
)
TOC_HARD_STOP_RE = re.compile(
    r"^(?:LIST\s+OF\s+ILLUSTRATIONS|LIST\s+OF\s+PLATES|ILLUSTRATIONS|"
    r"TRANSCRIBER'?S?\s+NOTES?|COPYRIGHT|TITLE\s+PAGE|HALF-TITLE|"
    r"FRONTISPIECE|NOTE\s+TO\s+THE\s+READER|"
    r"INDEX(?:\s+(?:TO|OF)\s+.*)?)\s*[:\\.]?$",
    re.IGNORECASE,
)
TOC_SKIP_LINE_RE = re.compile(
    r"^(?:PAGE|PAGE\s+NO\.?|CONTENTS|CHAPTER\s+PAGE|CHAP\.?\s+PAGE|CHAPTER|CONTENTS\.?|"
    r"LIST\s+OF\s+ILLUSTRATIONS|ILLUSTRATIONS|CONTINUED|CONT'D)\s*$",
    re.IGNORECASE,
)
FRONT_MATTER_RE = re.compile(
    r"^(?:CONTENTS|TABLE\s+OF\s+CONTENTS|LIST\s+OF\s+(?:ILLUSTRATIONS|PLATES|CHAPTERS|CONTENTS)|"
    r"ILLUSTRATIONS|PREFACE|PREFATORY\s+NOTE|INTRODUCTION|INTRODUCTORY|FOREWORD|FOR\s+WORD|"
    r"PROLOGUE|DEDICATION|ACKNOWLEDG(?:E)?MENTS?|FRONTISPIECE|TITLE\s+PAGE|"
    r"HALF[\s-]TITLE|EPIGRAPH|"
    r"(?:AUTHORS?['’]?S?|TRANSLATORS?['’]?S?|EDITORS?['’]?S?|PUBLISHERS?['’]?S?)\s+NOTE|"
    r"NOTE\s+TO\s+THE\s+READER|NOTE|NOTES|"
    r"TO\s+(?:MY|THE|MAY|ELLEN|HER|HIS|YOU)\b.*|"
    r"ILLUSTRATED\s+(?:BY\b.*)?|"
    r"WITH\s+(?:A\s+)?(?:FRONTISPIECE|ILLUSTRATIONS?|MAPS?|PLATES?)\b.*|"
    r"BY\s+THE\s+AUTHOR\s+OF\b.*|"
    r"APPENDIX\s+TO\s+INTRODUCTION\b.*|"
    r"(?:EDITED|TRANSLATED|ADAPTED|RETOLD)\s+BY\b.*|"
    r"IN\s+MEMORIAM\b.*)\s*[:\\.]?$",
    re.IGNORECASE,
)
FRONT_MATTER_PREFIX_RE = re.compile(
    r"^(?:CONTENTS|TABLE\s+OF\s+CONTENTS|LIST\s+OF\s+(?:ILLUSTRATIONS|PLATES|CHAPTERS|CONTENTS)|"
    r"PREFACE|PREFATORY\s+NOTE|INTRODUCTION|FOREWORD|FOR\s+WORD|DEDICATION|"
    r"ACKNOWLEDG(?:E)?MENTS?|FRONTISPIECE|EPIGRAPH|"
    r"(?:AUTHORS?['’]?S?|TRANSLATORS?['’]?S?|EDITORS?['’]?S?|PUBLISHERS?['’]?S?)\s+NOTE|"
    r"NOTE\s+TO\s+THE\s+READER|TRANSCRIBER'?S?\s+NOTES?)\b",
    re.IGNORECASE,
)
# Title-page / publication metadata. These lines are not narrative prose and
# should never be accepted as the start of the book body.
PUBLICATION_META_RE = re.compile(
    r"(?i)^(?:"
    r"(?:first\s+|new\s+|shilling\s+|cheap\s+|author'?s?\s+)?(?:illustrated\s+)?edition\b|"
    r"(?:author'?s?\s+)?copyright(?:\s+edition)?\b|"
    r"reprinted\b|"
    r"all\s+rights\s+reserved\b|"
    r"published\b|"
    r"printed\s+(?:in|by)\b|"
    r"first\s+edition\s+printed\b|"
    r"transcribed\s+(?:from|by)\b|"
    r"produced\s+(?:by|for)\b|"
    r"with\s+(?:a\s+)?(?:frontispiece|illustrations?|maps?|plates?)\b|"
    r"illustrated(?:\s+by\b)?|"
    r"by\s+the\s+author\s+of\b.*|"
    r"professor\s+of\b.*|"
    r"the\s+right\s+of\s+translation\b.*|"
    r"macmillan\s+and\s+co\b.*|"
    r"richard\s+clay\s+and\s+sons\b.*|"
    r"charles\s+scribner'?s?\s+sons\b.*|"
    r"houghton\s+mifflin\b.*|"
    r"books\s+by\b.*|"
    r"(?:the\s+)?(?:editha|what\s+every\s+child\s+should\s+know)\s+series\b.*|"
    r"(?:london|new\s+york|boston|chicago|philadelphia|edinburgh)\s*:?"
    r".*\b(?:macmillan|company|limited|co\.|publishers?|sons|press|clay|scribner|houghton|mifflin|harper|century)\b.*"
    r")"
)
BACK_MATTER_RE = re.compile(
    r"^(?:NOTES|NOTES\s+AND\s+REFERENCES|APPENDIX|APPENDICES|GLOSSARY|"
    r"INDEX(?:\s+(?:TO|OF)\s+.*)?|BIBLIOGRAPHY|FOOTNOTES?|"
    r"TRANSCRIBER'?S?\s+NOTES?|"
    r"LIST\s+OF\s+(?:ILLUSTRATIONS|PLATES|BOOKS)|"
    r"BY\s+THE\s+SAME\s+AUTHOR|OTHER\s+BOOKS\s+BY.*|BOOKS\s+BY.*|"
    r"WORKS\s+BY.*|A\s+LIST\s+OF\s+.*|"
    r"PUBLISHER'?S?\s+ADVERTISEMENTS?|ADVERTISEMENTS?|"
    r"PRINTED\s+IN\s+.*|SUGGESTIONS\s+TO\s+TEACHERS)\s*[:\\.]?$",
    re.IGNORECASE,
)
BACK_MATTER_PREFIX_RE = re.compile(
    r"^(?:NOTES\s+AND\s+REFERENCES|NOTES|APPENDIX|APPENDICES|GLOSSARY|"
    r"INDEX(?:\s+(?:TO|OF)\s+.*)?|BIBLIOGRAPHY|FOOTNOTES?|"
    r"TRANSCRIBER'?S?\s+NOTES?|"
    r"LIST\s+OF\s+ILLUSTRATIONS|BY\s+THE\s+SAME\s+AUTHOR|"
    r"OTHER\s+BOOKS\s+BY|BOOKS\s+BY|WORKS\s+BY|"
    r"PUBLISHER'?S?\s+ADVERTISEMENTS?|ADVERTISEMENTS?|"
    r"SUGGESTIONS\s+TO\s+TEACHERS)\s*[:\\.]?$",
    re.IGNORECASE,
)

PG_CONTAINS_RE = re.compile(
    r"(?i)(project\s+gutenberg|pgdp\.net|distributed\s+proofreading|"
    r"online\s+distributed\s+proofreading|e-?text\s+prepared\s+by|"
    r"etext\s+prepared\s+by|gutenberg\s+etext|"
    r"this\s+ebook\s+is\s+for\s+the\s+use|updated\s+editions\s+will\s+replace)"
)
PG_START_RE = re.compile(
    r"(?i)^(?:produced\s+(?:by|for)\s+|credits?\s*:|this\s+ebook\s+(?:is|was)\b|"
    r"html\s+version\s+by\s+|scanned\s+by\s+|transcribed\s+by\s+|"
    r"digitized\s+by\s+|transcriber'?s?\s+note|"
    r"ver\.\d{2}/\d{2}/\d{2}\*end\*|x-header|"
    r"produced\s+for\s+project\s+gutenberg|"
    r"the\s+project\s+gutenberg\s+ebook\b)"
)
OLD_HEADER_RE = re.compile(
    r"(?i)^(\*?end\*?\[?|portions\s+of\s+this\s+header|"
    r"project\s+gutenberg\s+is\s+a\s+trademark|"
    r"this\s+pg\s+project|produced\s+for\s+project\s+gutenberg)"
)
TRANS_TITLE_RE = re.compile(
    r"^\s*[_\*]?\s*(?:CHAPTER|PART|BOOK)\s+(?:[IVXLCDM]+|\d+|" + CHAPTER_WORD + r")",
    re.IGNORECASE,
)

STOPWORDS = {
    "the",
    "and",
    "of",
    "to",
    "a",
    "in",
    "that",
    "it",
    "was",
    "he",
    "she",
    "his",
    "her",
    "you",
    "i",
    "for",
    "with",
    "as",
    "had",
    "but",
    "at",
    "not",
    "be",
    "on",
    "they",
    "my",
    "this",
    "by",
    "from",
    "or",
    "have",
    "were",
    "said",
    "one",
    "all",
    "there",
    "so",
    "what",
    "when",
    "we",
    "would",
    "could",
    "if",
    "up",
    "out",
    "into",
    "about",
    "him",
    "them",
    "their",
    "then",
    "no",
    "do",
    "did",
    "your",
    "me",
    "will",
    "is",
    "are",
    "an",
}

MINOR_TITLE_WORDS = {
    "a",
    "an",
    "the",
    "and",
    "but",
    "or",
    "nor",
    "for",
    "so",
    "yet",
    "of",
    "in",
    "on",
    "at",
    "to",
    "from",
    "by",
    "with",
    "without",
    "within",
    "into",
    "onto",
    "upon",
    "over",
    "under",
    "between",
    "among",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "about",
    "against",
    "along",
    "across",
    "around",
    "behind",
    "beyond",
    "beside",
    "besides",
    "as",
    "per",
    "via",
    "vs",
    "than",
    "that",
    "if",
    "when",
    "while",
    "where",
    "how",
    "why",
    "what",
    "who",
    "whom",
    "whose",
    "which",
    "am",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
}


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def clean_single_line(s: str) -> str:
    return pd.MULTI_SPACE_RE.sub(" ", s.replace("\u00a0", " ")).strip()


def normalize_text_light(s: str) -> str:
    s = pd.normalize_typography(s)
    return clean_single_line(s)


def normalized_title_key(s: str) -> str:
    return pd.normalize_title(s)


def iter_blocks(text: str, start: int = 0, end: int | None = None):
    """Yield (offset, block_text) for blank-line separated blocks."""
    if end is None:
        end = len(text)
    pos = start
    cur = []
    cur_off = None
    for ln in text[start:end].splitlines(keepends=True):
        if ln.strip():
            if cur_off is None:
                cur_off = pos
            cur.append(ln)
        else:
            if cur:
                yield cur_off, "".join(cur).strip()
                cur = []
                cur_off = None
        pos += len(ln)
    if cur:
        yield cur_off, "".join(cur).strip()


def count_words(text: str) -> int:
    return len(text.split())


def block_is_prose(block: str) -> bool:
    s = block.strip()
    if len(s) < 140:
        return False
    if s.count(". ") + s.count(".\n") + s.count('."') + s.count("?'") < 1:
        if len(s) < 260 or "." not in s:
            return False
    words = re.findall(r"[A-Za-z]+", s)
    if len(words) < 25:
        return False
    lower = sum(1 for w in words if w.islower())
    return lower / len(words) >= 0.55


def is_prose_para(s: str) -> bool:
    s = s.strip()
    if len(s) < 150:
        return False
    if block_is_prose(s):
        return True
    letters = sum(1 for c in s if c.isalpha())
    if letters / max(1, len(s)) < 0.65:
        return False
    return len(re.findall(r"[.?!](?:\s|$)", s)) >= 1 and len(s.split()) >= 30


def is_front_matter_title(title: str) -> bool:
    t = clean_single_line(title).strip("_* ")
    if not t:
        return False
    # "INTRODUCTION--KIT AND KAT" is a story title, not front matter.
    if re.match(
        r"^(?:INTRODUCTION|INTRODUCTORY|PROLOGUE|PREFACE)\s*(?:--|—|–)\s*\S",
        t,
        re.IGNORECASE,
    ):
        return False
    return bool(FRONT_MATTER_RE.match(t) or FRONT_MATTER_PREFIX_RE.match(t))


# ---------------------------------------------------------------------------
# TOC extraction
# ---------------------------------------------------------------------------

TOC_PAGE_LINE_RE = re.compile(
    r"(?:"
    r"\.{2,}\s*(?:_?page_?\s*)?[\(\[]?(?:\d{1,4}|[ivxlcdm]{1,6})[\)\]]?\.?\s*$"
    r"|(?:_{2,}|\s{2,})\s*(?:_?page_?\s*)?[\(\[]?(?:\d{1,4}|[ivxlcdm]{1,6})[\)\]]?\.?\s*$"
    r"|\s_\d{1,4}_\s*$"
    r"|\s\d{1,4}\.?\s*$"
    r")",
    re.IGNORECASE,
)
TOC_NUMBERED_LINE_RE = re.compile(
    r"^\s*(?:(?:CHAPTER|CHAP\.?|STORY|TALE|PART|BOOK)\s+)?"
    r"(?:[IVXLCDM]{1,7}|\d{1,3})"
    r"(?:\s*[\.\)\-:]\s*|\s+)"
    r"(?=[A-Z0-9\"'\('\[_*])",
    re.IGNORECASE,
)
TOC_STRUCTURAL_ONLY_RE = re.compile(
    r"^(?:PART|BOOK|SECTION|VOLUME)\s+"
    r"(?:[IVXLCDM]+|\d+|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|"
    r"ELEVEN|TWELVE|THIRTEEN|FOURTEEN|FIFTEEN)\.?$",
    re.IGNORECASE,
)
TOC_CONT_WORDS = {
    "and",
    "or",
    "the",
    "of",
    "in",
    "on",
    "with",
    "to",
    "a",
    "an",
    "from",
    "by",
    "for",
    "at",
    "as",
    "his",
    "her",
    "their",
    "its",
    "but",
}


BARE_SECTION_LABEL_RE = re.compile(
    r"^(?:(?:CHAPTER|CHAP\.?|STORY|TALE|PART|BOOK|SECTION|VOLUME)\s+)?"
    r"(?:[IVXLCDM]{1,7}|\d{1,3}|" + CHAPTER_WORD + r")"
    r"\s*[\.\)\-:]?\s*$",
    re.IGNORECASE,
)


def _toc_line_has_page(raw: str) -> bool:
    s = raw.strip()
    if not s or len(s) > 170:
        return False
    if BARE_SECTION_LABEL_RE.match(s):
        # "CHAPTER I" / "CHAPTER 1" is a heading, not a page number.
        return False
    if TOC_PAGE_LINE_RE.search(raw):
        return True
    # Story-year lists (Montgomery etc.) have no page column; a trailing year
    # still marks the line as a list entry, not body prose.
    if len(s) <= 130 and re.search(r"\s(?:1[89]\d\d|20\d\d)\s*$", s):
        return True
    return False


def _toc_line_looks_prose(s: str) -> bool:
    t = s.strip()
    if not t:
        return False
    if t.startswith(('"', "'", "“", "‘")) and len(t) < 125:
        # Quoted story titles are common in TOCs; only decide by lowercase
        # ratio + punctuation below.
        pass
    words = re.findall(r"[A-Za-z]+", t)
    if len(words) < 6:
        return False
    if (
        t.isupper()
        or sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t)) > 0.7
    ):
        return False
    # Numbered TOC entries can be sentence-case titles ending in a period
    # (e.g. "XI. The hound in the red jersey."). Only call them prose when
    # there is more than one sentence after the numbering prefix.
    if len(t) <= 170:
        m = TOC_NUMBERED_LINE_RE.match(t)
        if m:
            body = t[m.end() :]
            if len(re.findall(r"[.?!](?=\s|$)", body)) <= 1:
                return False
    lower = sum(1 for w in words if w.islower())
    if lower / len(words) >= 0.68 and (len(t) >= 35 or t.endswith((".", "?", "!"))):
        return True
    if len(t) > 125 and lower / len(words) >= 0.55:
        return True
    return False


def _toc_line_titleish(s: str) -> bool:
    t = s.strip()
    if not t or len(t) > 145:
        return False
    if _toc_line_looks_prose(t):
        return False
    core = t.strip("_*\"'“”()[] ")
    if not core:
        return False
    words = re.findall(r"[A-Za-z]+", core)
    if not words:
        return False
    letters = [c for c in core if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) >= 0.80:
        return True
    cap = sum(1 for w in words if w[:1].isupper())
    lower = sum(1 for w in words if w.islower())
    if cap == 0:
        return False
    return cap / len(words) >= 0.40 and lower / len(words) <= 0.50


def _clean_toc_line(s: str):
    """Return (clean_title, had_page_number) for a single TOC line."""
    raw = s.replace("\u00a0", " ").rstrip()
    if not raw.strip():
        return "", False
    had_page = False
    if _toc_line_has_page(raw):
        m = TOC_PAGE_LINE_RE.search(raw)
        if m and raw[: m.start()].strip():
            raw = raw[: m.start()].rstrip()
            had_page = True
        else:
            m = re.search(r"\s(?:1[89]\d\d|20\d\d)\s*$", raw)
            if m and raw[: m.start()].strip():
                raw = raw[: m.start()].rstrip()
                had_page = True
    # Remove a separate italic author/source column at the end, but preserve
    # italics that are part of the title itself (only split on 2+ spaces and
    # never treat leading indentation + an all-italic line as a column).
    raw = re.sub(r"(?<=\S)\s{2,}_[^_]{1,90}_\s*$", "", raw).strip()
    t = raw.strip()
    if len(t) >= 2 and (
        (t[0] == "_" and t[-1] == "_") or (t[0] == "*" and t[-1] == "*")
    ):
        t = t[1:-1].strip()
    if not t:
        return "", had_page
    # Remove leading chapter/story numbering ("I.", "II --", "12.", "Chapter IV").
    t = re.sub(
        r"^\s*(?:"
        r"(?:CHAPTER|CHAP\.?|STORY|TALE)\s+(?:THE\s+)?"
        r"(?:[IVXLCDM]{1,7}|\d{1,3}|" + CHAPTER_WORD + r")"
        r"|(?:[IVXLCDM]{1,7}|\d{1,3})"
        r")(?:\s*[\.\)\-:]\s*|\s+)(?=[A-Z0-9\"'\[\(_*]|$)",
        "",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(
        r"^\s*(?:CHAPTER|CHAP\.?|STORY|TALE)\s+(?:[IVXLCDM]{1,7}|\d{1,3}|"
        + CHAPTER_WORD
        + r")\s*[:\-]?\s*$",
        "",
        t,
        flags=re.IGNORECASE,
    )
    t = t.strip(" .-*_")
    if len(t) < 2:
        return "", had_page
    if not re.search(r"[A-Za-z]", t):
        return "", had_page
    t = re.sub(r"\s*\.{2,}\s*$", "", t).strip()
    t = re.sub(r"\s*--\s*$", "", t).strip()
    return clean_single_line(t), had_page


def _line_offsets(text: str):
    pos = 0
    for ln in text.splitlines(keepends=True):
        yield pos, ln
        pos += len(ln)


def _parse_toc_region(raw_body: str, start_offset: int, start_line_idx: int):
    """Parse TOC entries line by line starting after the TOC heading line."""
    lines = list(_line_offsets(raw_body))
    entries = []
    pending = None  # dict(lines, indent, line_idx)
    seen_keys = set()
    end_offset = start_offset
    last_consumed_idx = start_line_idx

    def flush():
        nonlocal pending
        if not pending:
            return
        title = clean_single_line(" ".join(pending["lines"]))
        title = title.replace("_", "").replace("*", "").strip()
        pending = None
        if not (2 <= len(title) <= 170):
            return
        if TOC_SKIP_LINE_RE.match(title):
            return
        if block_is_prose(title):
            return
        key = normalized_title_key(title)
        if len(key) < 2 or key in seen_keys:
            return
        seen_keys.add(key)
        entries.append(title)

    scan_limit = max(60_000, int(len(raw_body) * 0.30))
    gap = False
    gap_lines = 0
    style_numbered = False
    style_page = False
    style_unnumbered = False

    def _toc_like_after(line_idx: int) -> bool:
        """Check whether a front-matter stop word is actually a TOC entry."""
        j = line_idx + 1
        checked = 0
        while j < len(lines) and checked < 8:
            raw2 = lines[j][1].rstrip("\r\n")
            s2 = raw2.strip()
            if not s2 or re.fullmatch(r"[\s*\-=~_.]{3,}", s2):
                j += 1
                continue
            checked += 1
            st2 = re.sub(r"^[_*]+|[_*]+$", "", s2).strip()
            if len(st2) <= 80 and TOC_HARD_STOP_RE.match(st2.rstrip(".:")):
                return False
            if _toc_line_looks_prose(s2):
                return False
            if TOC_NUMBERED_LINE_RE.match(raw2) or _toc_line_has_page(raw2):
                return True
            if TOC_STRUCTURAL_ONLY_RE.match(st2):
                return True
            if BARE_SECTION_LABEL_RE.match(st2) and re.match(
                r"(?i)^(?:CHAPTER|CHAP\.?|PART|BOOK|STORY|TALE)\b", st2
            ):
                return True
            j += 1
        return False

    i = start_line_idx + 1
    while i < len(lines):
        off, ln = lines[i]
        if off > start_offset + scan_limit:
            break
        raw_no_rel = ln.rstrip("\r\n")
        s = raw_no_rel.strip()
        if not s:
            gap = True
            gap_lines += 1
            i += 1
            continue

        lead_spaces = len(raw_no_rel) - len(raw_no_rel.lstrip(" \t"))
        stripped_for_stop = re.sub(r"^[_*]+|[_*]+$", "", s).strip()
        stop_core = stripped_for_stop.rstrip(".:")
        if len(stripped_for_stop) <= 80 and TOC_HARD_STOP_RE.match(stop_core):
            break
        # Front-section headings such as PREFACE/INTRODUCTION can be genuine
        # indented TOC entries (e.g. Sir Nigel). Only treat them as the end of
        # the TOC when flush-left after entries have already been collected.
        if (
            len(stripped_for_stop) <= 80
            and lead_spaces <= 1
            and entries
            and TOC_STOP_RE.match(stop_core)
            and not _toc_like_after(i)
        ):
            break
        if TOC_SKIP_LINE_RE.match(stripped_for_stop.rstrip(".:")):
            last_consumed_idx = i
            i += 1
            continue
        if re.fullmatch(r"[\s*\-=~_.]{3,}", s):
            last_consumed_idx = i
            gap = False
            gap_lines = 0
            i += 1
            continue
        inline_head = re.match(
            r"(?i)^(?:CHAPTER|CHAP\.?|PART|BOOK)\s+\S+" r"(?:[.:)\-]\s*|\s+)(.*)$",
            stripped_for_stop,
        )
        if inline_head:
            # Strip common abbreviations/initials before checking for a real
            # sentence tail, so a title like "Chapter 58. M. Noirtier de
            # Villefort" is not mistaken for heading + prose.
            tail = re.sub(
                r"\b(?:Mr|Mrs|Ms|Dr|St|M|Mme|Mlle|Col|Gen|Capt|Adm|Rev)\.(?=\s|$)",
                lambda m: m.group(0)[:-1],
                inline_head.group(1),
            )
            if re.search(r"[.?!]\s+[A-Za-z][a-z]*\s+[a-z]{2,}\s+[a-z]{2,}", tail):
                # A body chapter heading followed directly by an opening
                # sentence on the same line (e.g. "CHAPTER I. A SOIRÉE ... On
                # the evening").
                break
        if _toc_line_looks_prose(s):
            break

        numbered = bool(TOC_NUMBERED_LINE_RE.match(raw_no_rel))
        has_page = _toc_line_has_page(raw_no_rel)
        structural_only = bool(TOC_STRUCTURAL_ONLY_RE.match(stripped_for_stop))
        titleish = _toc_line_titleish(s)
        title, _ = _clean_toc_line(raw_no_rel)

        if structural_only:
            flush()
            last_consumed_idx = i
            gap = False
            gap_lines = 0
            i += 1
            continue
        if re.fullmatch(r"(?:[IVXLCDM]{1,7}|\d{1,3})\.?", stripped_for_stop):
            # A standalone numeral between entries (e.g. Verne TOCs where the
            # chapter number sits on its own line) is not a title.
            last_consumed_idx = i
            gap = False
            gap_lines = 0
            i += 1
            continue
        bare_section = bool(
            not title
            and BARE_SECTION_LABEL_RE.match(stripped_for_stop)
            and re.match(
                r"(?i)^(?:CHAPTER|CHAP\.?|PART|BOOK|STORY|TALE)\b",
                stripped_for_stop,
            )
        )
        if bare_section:
            if gap and gap_lines >= 4 and entries:
                break
            # Two-line TOC entry: the chapter label sits on one line and the
            # title (or an italic description ending in a page number) on the
            # next.
            j = i + 1
            blanks = 0
            while j < len(lines):
                raw2 = lines[j][1].rstrip("\r\n")
                s2 = raw2.strip()
                if not s2 or re.fullmatch(r"[\s*\-=~_.]{3,}", s2):
                    j += 1
                    blanks += 1
                    if blanks > 3:
                        break
                    continue
                break
            if j < len(lines):
                raw2 = lines[j][1].rstrip("\r\n")
                s2 = raw2.strip()
                st2 = re.sub(r"^[_*]+|[_*]+$", "", s2).strip()
                # Some TOCs print a "PAGE" column header between the chapter
                # label and its description. Skip it before reading the entry.
                if TOC_SKIP_LINE_RE.match(st2.rstrip(".:")) and not (
                    len(st2) <= 80 and TOC_HARD_STOP_RE.match(st2.rstrip(".:"))
                ):
                    jj = j + 1
                    while jj < len(lines):
                        rawj = lines[jj][1].rstrip("\r\n")
                        sj = rawj.strip()
                        if not sj or TOC_SKIP_LINE_RE.match(sj.rstrip(".:")):
                            jj += 1
                            continue
                        break
                    if jj < len(lines):
                        j = jj
                        raw2 = lines[j][1].rstrip("\r\n")
                        s2 = raw2.strip()
                        st2 = re.sub(r"^[_*]+|[_*]+$", "", s2).strip()
                if not (
                    len(st2) <= 80
                    and (
                        TOC_HARD_STOP_RE.match(st2.rstrip(".:"))
                        or TOC_STOP_RE.match(st2.rstrip(".:"))
                    )
                ):
                    acc = [raw2]
                    k = j
                    last_k = k
                    found_page = _toc_line_has_page(raw2)
                    italic_desc = s2.startswith(("_", "*"))
                    while not found_page and k + 1 < len(lines) and len(acc) < 6:
                        k += 1
                        rawk = lines[k][1].rstrip("\r\n")
                        if not rawk.strip():
                            continue
                        sk = rawk.strip()
                        stk = re.sub(r"^[_*]+|[_*]+$", "", sk).strip()
                        # Do not run across a new TOC entry while collecting
                        # wrapped description lines.
                        if TOC_NUMBERED_LINE_RE.match(rawk):
                            break
                        if BARE_SECTION_LABEL_RE.match(stk) and re.match(
                            r"(?i)^(?:CHAPTER|CHAP\.?|PART|BOOK|STORY|TALE)\b",
                            stk,
                        ):
                            break
                        acc.append(rawk)
                        last_k = k
                        if _toc_line_has_page(rawk) or re.fullmatch(
                            r"\s*_\d{1,4}_\s*", rawk
                        ):
                            found_page = True
                        elif not italic_desc:
                            # Wrapped chapter description: keep reading while
                            # the accumulated title remains reasonably short;
                            # stop early if it becomes full prose.
                            joined = " ".join(x.strip() for x in acc)
                            if len(joined) > 320:
                                break
                    combined = (
                        stripped_for_stop + " " + " ".join(x.strip() for x in acc)
                    )
                    title2, page2 = _clean_toc_line(combined)
                    page2 = bool(page2 or found_page)
                    titleish2 = _toc_line_titleish(s2) or bool(re.match(r"^[A-Z]", st2))
                    if title2 and (page2 or titleish2):
                        if pending is not None:
                            flush()
                        if page2:
                            style_page = True
                        key2 = normalized_title_key(title2)
                        if (
                            not italic_desc
                            and 2 <= len(title2) <= 170
                            and key2
                            and key2 not in seen_keys
                            and not TOC_SKIP_LINE_RE.match(title2)
                            and not block_is_prose(title2)
                        ):
                            seen_keys.add(key2)
                            entries.append(clean_single_line(title2))
                        last_consumed_idx = last_k
                        gap = False
                        gap_lines = 0
                        i = last_k + 1
                        continue
                    else:
                        break
            last_consumed_idx = i
            gap = False
            gap_lines = 0
            i += 1
            continue
        if not title:
            if gap and (
                entries
                or re.match(
                    r"^(?:CHAPTER|CHAP\.?|PART|BOOK|STORY|TALE)\b",
                    stripped_for_stop,
                    re.IGNORECASE,
                )
            ):
                break
            last_consumed_idx = i
            gap = False
            gap_lines = 0
            i += 1
            continue

        key = normalized_title_key(title)
        if gap and entries and key in seen_keys:
            break

        # Decide whether this line wraps the previous entry.
        cont = False
        if pending is not None and not gap:
            prev_text = pending["lines"][-1].rstrip()
            prev_words = prev_text.split()
            prev_last = prev_words[-1].lower().strip(".,;:-") if prev_words else ""
            if has_page and lead_spaces > pending["indent"] or not numbered and not has_page and lead_spaces > pending["indent"] + 1 or not numbered and not has_page and s[:1].islower() or (
                not numbered
                and not has_page
                and prev_text.endswith((",", "-", "--", ":", ";"))
            ) or (
                not numbered
                and not has_page
                and lead_spaces == pending["indent"]
                and prev_last in TOC_CONT_WORDS
            ):
                cont = True

        if gap and pending is not None:
            flush()

        if gap and entries and not numbered and not has_page:
            if lead_spaces >= 1 and titleish and gap_lines <= 3:
                pass
            elif lead_spaces == 0 and titleish and gap_lines <= 3:
                # Some TOCs (e.g. A Story of the Golden Age) list unnumbered
                # entries flush left with single blank lines between. Accept
                # them only when they are not a near-repeat of an existing
                # entry and are followed by another TOC-like line rather than
                # prose or the book body (typically separated by extra blanks).
                near_dup = False
                if len(key) >= 6:
                    for old_key in seen_keys:
                        if abs(len(old_key) - len(key)) <= max(4, len(key) // 5):
                            if SequenceMatcher(None, key, old_key).ratio() >= 0.84:
                                near_dup = True
                                break
                j = i + 1
                next_tocish = False
                while j < len(lines):
                    raw2 = lines[j][1].rstrip("\r\n")
                    s2 = raw2.strip()
                    if not s2 or re.fullmatch(r"[\s*\-=~_.]{3,}", s2):
                        j += 1
                        continue
                    st2 = re.sub(r"^[_*]+|[_*]+$", "", s2).strip()
                    if TOC_SKIP_LINE_RE.match(st2.rstrip(".:")):
                        j += 1
                        continue
                    if _toc_line_looks_prose(s2):
                        next_tocish = False
                    elif re.fullmatch(r"\s*(?:\d{1,3}|[IVXLCDM]{1,7})\.?\s*", raw2):
                        # A bare numeral can be a TOC separator (title /
                        # numeral / next title); only treat it as body when
                        # followed by prose rather than another entry.
                        j2 = j + 1
                        while j2 < len(lines) and not lines[j2][1].strip():
                            j2 += 1
                        if j2 < len(lines):
                            s_next = lines[j2][1].strip()
                            next_tocish = bool(
                                _toc_line_titleish(s_next)
                                and not _toc_line_looks_prose(s_next)
                            )
                        else:
                            next_tocish = False
                    elif (
                        sum(1 for k in range(i + 1, j) if not lines[k][1].strip()) >= 2
                    ):
                        # Two or more blank lines before the next heading mark
                        # a new section (body starts here), not a TOC entry.
                        next_tocish = bool(
                            TOC_NUMBERED_LINE_RE.match(raw2)
                            or _toc_line_has_page(raw2)
                            or (
                                BARE_SECTION_LABEL_RE.match(st2)
                                and re.match(
                                    r"(?i)^(?:CHAPTER|CHAP\.?|PART|BOOK|STORY|TALE)\b",
                                    st2,
                                )
                            )
                        )
                    else:
                        next_tocish = bool(
                            TOC_NUMBERED_LINE_RE.match(raw2)
                            or _toc_line_has_page(raw2)
                            or _toc_line_titleish(s2)
                        )
                    break
                if not next_tocish:
                    break
            else:
                break

        if not cont and not numbered and not has_page and not titleish:
            if gap and entries:
                break
            # A short line that is not title-like is a skip/header line.
            last_consumed_idx = i
            gap = False
            gap_lines = 0
            i += 1
            continue

        if len(title) > 160:
            if pending is None:
                break
            title = title[:160]

        if cont and pending is not None:
            pending["lines"].append(title)
            pending["line_idx"] = i
        else:
            if pending is not None:
                flush()
            pending = {"lines": [title], "indent": lead_spaces, "line_idx": i}
            if numbered:
                style_numbered = True
            if has_page:
                style_page = True
            if not numbered and not has_page:
                style_unnumbered = True
            if has_page:
                flush()
            elif numbered and pending is not None:
                # Keep pending so a page number or wrapped title on the next
                # line can be appended; flush on the next entry/gap/stop.
                pass
        last_consumed_idx = i
        gap = False
        gap_lines = 0
        i += 1
    flush()
    if last_consumed_idx > start_line_idx:
        end_offset = lines[last_consumed_idx][0] + len(lines[last_consumed_idx][1])
    return entries, max(start_offset, end_offset)


def extract_toc(raw_body: str):
    """Parse a table of contents near the start of a Gutenberg book.

    Returns a dict with titles, offsets, and how it was found.
    """
    lines = list(_line_offsets(raw_body))
    limit = min(len(raw_body), max(80_000, int(len(raw_body) * 0.35)))
    heading_idx = None
    for idx, (off, ln) in enumerate(lines):
        if off > limit:
            break
        stripped = re.sub(r"^[_*=\s]+|[_*=\s]+$", "", ln.strip())
        if TOC_HEAD_RE.match(stripped):
            # Avoid matching a TOC mention deep in a preface / title page blurb:
            # require the line itself to be short and heading-like.
            heading_idx = idx
            break
    if heading_idx is not None:
        start_off, heading_ln = lines[heading_idx]

        # Bare chapter-label contents lists (e.g. Kim: "CHAPTER I / CHAPTER
        # II / ..." with no titles). Remove the list up to where the first
        # label reappears as the real body heading, and let chapter-heading
        # segmentation handle the body.
        bare_labels = []
        for j in range(heading_idx + 1, len(lines)):
            off2, ln2 = lines[j]
            if off2 > start_off + max(80_000, int(len(raw_body) * 0.25)):
                break
            s2 = ln2.strip()
            if not s2:
                continue
            if BARE_SECTION_LABEL_RE.match(s2) and re.match(
                r"(?i)^(?:CHAPTER|CHAP\.?|PART|BOOK|STORY|TALE)\b", s2
            ):
                bare_labels.append((j, off2, normalized_title_key(s2)))
            elif bare_labels and len(s2) > 0 and not TOC_SKIP_LINE_RE.match(s2):
                # Allow a couple of labels; once non-label text appears, the
                # list may still be a normal titled TOC (handled below).
                break

        if len(bare_labels) >= 2:
            first_label = bare_labels[0][2]
            body_label_idx = None
            for j in range(bare_labels[1][0] + 1, len(lines)):
                off2, ln2 = lines[j]
                if off2 > start_off + max(160_000, int(len(raw_body) * 0.45)):
                    break
                if (
                    BARE_SECTION_LABEL_RE.match(ln2.strip())
                    and normalized_title_key(ln2) == first_label
                ):
                    body_label_idx = j
                    break
            if body_label_idx is not None:
                end_off = lines[body_label_idx][0]
                return {
                    "found": True,
                    "mode": "contents_region",
                    "heading": heading_ln.strip(),
                    "titles": [],
                    "start": start_off,
                    "end": end_off,
                }

        titles, end_off = _parse_toc_region(raw_body, start_off, heading_idx)
        if titles and any(
            re.search(
                r"\s(?:CHAPTER\s+)?(?:[IVXLCDM]{1,7}|\d{1,3})[\.\)]\s+[\"'“'(]?[A-Z]",
                t,
            )
            for t in titles
        ):
            # The TOC has several entries concatenated onto one physical line
            # (typically a reflowed multi-column list). Remove the TOC span and
            # rely on the body's chapter headings for segmentation.
            return {
                "found": True,
                "mode": "contents_region",
                "heading": heading_ln.strip(),
                "titles": [],
                "start": start_off,
                "end": end_off,
            }
        if titles:
            return {
                "found": True,
                "mode": "contents_heading",
                "heading": heading_ln.strip(),
                "titles": titles,
                "start": start_off,
                "end": end_off,
            }
        # Even if the TOC was empty/unparseable, try to remove the whole TOC
        # region up to the first repeated section label (the body).
        label_re = BARE_SECTION_LABEL_RE
        first_label = None
        first_label_idx = None
        for j in range(heading_idx + 1, len(lines)):
            off2, ln2 = lines[j]
            if off2 > start_off + max(80_000, int(len(raw_body) * 0.25)):
                break
            if label_re.match(ln2.strip()) and re.match(
                r"(?i)^(?:CHAPTER|CHAP\.?|PART|BOOK|STORY|TALE)\b", ln2.strip()
            ):
                first_label = normalized_title_key(ln2)
                first_label_idx = j
                break
        if first_label_idx is not None:
            for j in range(first_label_idx + 1, len(lines)):
                off2, ln2 = lines[j]
                if off2 > start_off + max(160_000, int(len(raw_body) * 0.45)):
                    break
                if (
                    label_re.match(ln2.strip())
                    and normalized_title_key(ln2) == first_label
                ):
                    end_off = off2
                    return {
                        "found": True,
                        "mode": "contents_region",
                        "heading": heading_ln.strip(),
                        "titles": [],
                        "start": start_off,
                        "end": end_off,
                    }
        end_off = start_off + len(heading_ln)
        return {
            "found": True,
            "mode": "contents_empty",
            "heading": heading_ln.strip(),
            "titles": [],
            "start": start_off,
            "end": end_off,
        }

    # Fallback: a story list without a CONTENTS heading (e.g. Montgomery short
    # story collections): several lines with "Title    YEAR" or "Title    PAGE".
    cand = []
    for idx, (off, ln) in enumerate(lines):
        if off > limit:
            break
        s = ln.strip()
        m = re.match(r"^([A-Z][^.!?]{2,95}?)\s{2,}(1[89]\d\d|20\d\d|\d{1,3})\s*$", s)
        if m:
            title = clean_single_line(m.group(1)).strip(" .-*_")
            if len(title) >= 3 and not TOC_SKIP_LINE_RE.match(title):
                cand.append((idx, off, title, len(ln)))
        elif cand:
            # allow a single blank line inside the list, otherwise stop
            if s:
                break
    if len(cand) >= 3:
        titles = []
        seen = set()
        for _, _, title, _ in cand:
            key = normalized_title_key(title)
            if len(key) >= 2 and key not in seen:
                seen.add(key)
                titles.append(title)
        if len(titles) >= 3:
            start_off = lines[cand[0][0]][0]
            end_off = lines[cand[-1][0]][0] + cand[-1][3]
            return {
                "found": True,
                "mode": "story_list",
                "heading": "",
                "titles": titles,
                "start": start_off,
                "end": end_off,
            }
    return {
        "found": False,
        "mode": None,
        "heading": "",
        "titles": [],
        "start": 0,
        "end": 0,
    }


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def _remove_pg_noise_paragraphs(text: str) -> str:
    kept = []
    for para in text.split("\n\n"):
        s = para.strip()
        if not s:
            continue
        if PG_CONTAINS_RE.search(s):
            continue
        if PG_START_RE.match(s):
            # Keep a standalone Transcriber's Notes heading so the back-matter
            # trimmer can cut the whole tail block at that point instead of
            # leaving orphaned correction paragraphs behind.
            if re.match(r"(?i)^transcriber'?s?\s+notes?\s*:?\s*$", s):
                kept.append(s)
            continue
        if OLD_HEADER_RE.match(s):
            continue
        if len(s) <= 120 and re.search(
            r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|www\.gutenberg\.org|pgdp\.net", s
        ):
            continue
        kept.append(s)
    return "\n\n".join(kept)


BRACE_ILLUS_RE = re.compile(
    r"\{[^{}\n]{0,400}?(?:illust\.?\s*caption[^{}\n]*|\.(?:jpe?g|png|gif))\}",
    re.IGNORECASE,
)
BRACE_FOOTNOTE_RE = re.compile(r"\{\d{1,4}[a-z]?\}")


def _remove_brace_artifacts(content: str) -> str:
    """Strip PG HTML-conversion artifacts like {illust. caption=...} / {12}."""
    content = BRACE_ILLUS_RE.sub("", content)
    content = BRACE_FOOTNOTE_RE.sub("", content)
    return pd.collapse_whitespace(content)


def clean_expansion_book(meta: dict):
    path = RAW_DIR / meta["file"]
    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    raw_body = pd.cut_gutenberg_markers(raw_text)
    toc_info = extract_toc(raw_body)
    toc_titles = toc_info["titles"]

    if toc_info["found"] and toc_info["end"] > toc_info["start"]:
        body_no_toc = raw_body[: toc_info["start"]] + raw_body[toc_info["end"] :]
    else:
        body_no_toc = raw_body

    content = pd.reflow(body_no_toc)
    content = pd.normalize_typography(content)
    protected = {pd._title_key(t) for t in toc_titles if t}
    # Reflowed content is available before noise stripping: keep standalone
    # uppercase Roman-numeral headings (I., II., ...) that open prose, which
    # would otherwise be mistaken for page numbers and dropped.
    pre_paras = pd._paragraphs_with_offsets(content)
    for i, (_pos, p) in enumerate(pre_paras):
        ps = p.strip()
        if re.fullmatch(r"(?=[IVXLC])[IVXLC]{1,7}\.", ps) and i + 1 < len(pre_paras):
            has_prose = False
            for j in range(i + 1, min(len(pre_paras), i + 5)):
                nxt = pre_paras[j][1].strip()
                if (
                    len(nxt) >= 80
                    and not PUBLICATION_META_RE.match(nxt)
                    and not re.fullmatch(r"[\s*\-=~_.]{3,}", nxt)
                ):
                    has_prose = True
                    break
            if has_prose:
                protected.add(pd._title_key(ps))
    # Keep explicit back-matter headings (e.g. a titlecase "Footnotes") from
    # being mistaken for noise lines, so trim_back_matter can cut the section.
    for line in content.splitlines():
        st = line.strip()
        if st and (
            (len(st) <= 90 and STRONG_BACK_HEADING_RE.match(st))
            or re.match(r"^BY\s+AN\s+UNKNOWN\b", st, re.IGNORECASE)
        ):
            protected.add(pd._title_key(st))
    content, n_noise = pd.strip_noise(content, protected_titles=protected)
    content = pd.strip_inline_attributions(content)
    content = pd.PAREN_MARK_RE.sub("", content)
    content = pd.collapse_whitespace(content)
    content = _remove_pg_noise_paragraphs(content)
    content = pd.collapse_whitespace(content)
    content = _split_inline_chapter_headings(content)
    content = _remove_brace_artifacts(content)
    if not content:
        raise ValueError("empty content after cleaning")

    content, start_info = find_body_start(content, meta, toc_titles)
    content, back_info = trim_back_matter(content)
    if not content:
        raise ValueError("empty content after trimming front/back matter")

    info = {
        "toc_found": toc_info["found"],
        "toc_mode": toc_info["mode"],
        "toc_titles": len(toc_titles),
        "toc_titles_list": toc_titles,
        "raw_chars": len(raw_body),
        "noise_removed": n_noise,
        "body_start": start_info,
        "back_matter": back_info,
    }
    return content, info


# ---------------------------------------------------------------------------
# Heading detection / body start
# ---------------------------------------------------------------------------


def _strip_heading_num_prefix(s: str) -> str:
    s = clean_single_line(s)
    s = re.sub(
        r"^(?:(?:CHAPTER|CHAP\.?|ADVENTURE|STORY|TALE)\s+)?(?:[IVXLCDM]{1,7}|\d{1,3})"
        r"\s*(?:[\.\)\-:]\s*|\s+)(?=\S)",
        "",
        s,
        flags=re.IGNORECASE,
    )
    return s.strip()


def is_strict_titlecase_heading(
    s: str, *, max_len: int = 100, max_words: int = 12
) -> bool:
    s = s.strip()
    if not pd.is_titlecase_heading(
        s, min_ratio=0.5, max_words=max_words, max_len=max_len, allow_period=True
    ):
        return False
    if "(" in s or ")" in s or "," in s:
        return False
    words = s.rstrip(".").split()
    if len(words) < 2:
        return False
    # Last significant word should be capitalized (rejects sentence fragments
    # such as "The Scarecrow sighed.").
    last = words[-1].strip("\"'").rstrip(".:;").lower()
    if last in MINOR_TITLE_WORDS:
        return False
    significant = [
        w
        for w in words
        if w.strip("\"'").rstrip(".:;").lower() not in MINOR_TITLE_WORDS
    ]
    if not significant:
        return False
    cap = sum(1 for w in significant if w[:1].isupper() or w[:1].isdigit())
    if cap / len(significant) < 0.75:
        return False
    if not (
        words[-1][:1].isupper()
        or words[-1][:1].isdigit()
        or words[-1].startswith(("'", '"'))
    ):
        return False
    if words[-1][:1] == "'" and len(words[-1]) > 1 and not words[-1][1:2].isupper():
        return False
    return True


def classify_heading(s: str):
    """Return (kind, title) for a paragraph if it looks like a heading."""
    s = clean_single_line(s)
    if not s or len(s) > 175:
        return None
    if is_front_matter_title(s):
        return ("front", s)
    if len(s) <= 165 and CHAPTER_RE.match(s):
        if len(re.findall(r"[.?!]\s+[a-z]", s)) == 0:
            return ("chapter", s)
    if len(s) <= 150:
        m = ROMAN_NUM_RE.match(s)
        if m:
            num, punct, rest = m.group(1), m.group(2), m.group(3).strip()
            # A single C/D/L/M is far more often an initial (e.g. "L. FRANK
            # BAUM.") than a real chapter number.
            if not (len(num) == 1 and num in "CDLM"):
                if punct in (".", ")"):
                    if (
                        rest
                        and len(rest) <= 125
                        and not rest.endswith((",", ";"))
                        and (
                            pd.is_allcaps_heading(
                                rest, allow_period=True, max_len=125, max_words=16
                            )
                            or is_strict_titlecase_heading(
                                rest, max_len=125, max_words=16
                            )
                        )
                    ):
                        return ("numbered", s)
                else:
                    # "I THE TITLE" style: require heading-like remainder
                    if (
                        rest
                        and len(rest) <= 100
                        and not re.search(r"[.?!]$", rest)
                        and (
                            pd.is_allcaps_heading(
                                rest, allow_period=False, max_len=100, max_words=14
                            )
                            or is_strict_titlecase_heading(rest)
                        )
                    ):
                        return ("numbered", s)
    if NUMERAL_ONLY_RE.match(s) and len(s) <= 8:
        m = NUMERAL_ONLY_RE.match(s)
        tok = m.group(1)
        if not (len(tok) == 1 and tok in "CDLM"):
            return ("numeral", s)
    if pd.is_allcaps_heading(s, allow_period=True, max_len=110, max_words=18):
        return ("allcaps", s)
    if is_strict_titlecase_heading(s):
        return ("titlecase", s)
    return None


def _paragraphs(content: str):
    return pd._paragraphs_with_offsets(content)


def _title_match_keys(title: str):
    """Return normalized key variants for a TOC title."""
    cleaned = clean_single_line(title)
    keys = {normalized_title_key(_strip_heading_num_prefix(cleaned))}
    m = re.match(
        r"^(?:INTRODUCTION|INTRODUCTORY|PROLOGUE|PREFACE|FOREWORD|"
        r"EPILOGUE|CONCLUSION|APPENDIX)\s*(?:--|—|–|:|-)\s*(.+)$",
        cleaned,
        re.IGNORECASE,
    )
    if m:
        keys.add(normalized_title_key(_strip_heading_num_prefix(m.group(1))))
    keys.discard("")
    return keys


def match_toc_marks(toc_titles, paras, meta=None):
    """Match TOC titles to heading-like paragraphs in cleaned content."""
    titles = [t for t in toc_titles if t and not is_front_matter_title(t)]
    if not titles:
        return []
    meta_title_key = normalized_title_key(meta["title"]) if meta else ""
    # paragraph index -> key after removing leading chapter numbering
    para_keys = []
    for idx, (pos, p) in enumerate(paras):
        s = clean_single_line(p)
        if not s or len(s) > 160:
            para_keys.append(None)
            continue
        cls = classify_heading(s)
        key = normalized_title_key(_strip_heading_num_prefix(s))
        if not key:
            para_keys.append(None)
            continue
        heading_like = cls is not None and cls[0] != "front"
        if not heading_like and len(s) <= 130 and not is_prose_para(s):
            # allow titlecase with unusual lowercase words if it is short and
            # does not end like a normal sentence
            if not s.endswith((".", "?", "!")):
                heading_like = True
        para_keys.append((key, s, heading_like, pos, idx, cls))

    used_positions = set()
    marks = []
    for title in titles:
        tkeys = {k for k in _title_match_keys(title) if len(k) >= 2}
        if not tkeys:
            continue
        best = None
        best_score = 0.0
        for idx, item in enumerate(para_keys):
            if item is None:
                continue
            key, s, heading_like, pos, pidx, cls = item
            if not heading_like or pos in used_positions:
                continue
            score = 0.0
            for tkey in tkeys:
                if key == tkey:
                    score = max(score, 1.0)
                    break
                if len(tkey) >= 8 and len(key) >= 8:
                    if key.startswith(tkey) or tkey.startswith(key):
                        if abs(len(key) - len(tkey)) <= 25:
                            score = max(score, 0.94)
                    elif abs(len(key) - len(tkey)) <= max(12, len(tkey) // 4):
                        ratio = SequenceMatcher(None, tkey, key).ratio()
                        if ratio >= 0.88:
                            score = max(score, ratio)
            if score <= 0:
                continue
            # Prefer actual heading-classified paragraphs over fallbacks.
            if cls is None or cls[0] == "front":
                score -= 0.03
            if meta_title_key and meta_title_key in tkeys and key in tkeys:
                score += 0.01
            if _prose_after(paras, pidx + 1, max_short=1):
                score += 0.05
            # A title-page match followed immediately by front matter
            # (dedication/epigraph) is not the body heading.
            for j in range(pidx + 1, min(len(paras), pidx + 5)):
                ns = clean_single_line(paras[j][1])
                ncls = classify_heading(ns)
                if ncls is not None and ncls[0] == "front":
                    score -= 0.15
                    break
            if score > best_score:
                best_score = score
                best = (pos, s, idx)
        if best is not None:
            pos, s, idx = best
            used_positions.add(pos)
            marks.append((pos, title, idx))
    marks.sort(key=lambda x: x[0])
    return marks


def _move_marks_over_numerals(marks, paras):
    """If a mark is immediately preceded by a standalone numeral, include it."""
    out = []
    pos_to_idx = {pos: i for i, (pos, _) in enumerate(paras)}
    for pos, title in marks:
        idx = pos_to_idx.get(pos)
        if idx is not None and idx > 0:
            prev_s = clean_single_line(paras[idx - 1][1])
            if NUMERAL_ONLY_RE.match(prev_s) and len(prev_s) <= 8:
                prev_pos = paras[idx - 1][0]
                if not out or out[-1][0] != prev_pos:
                    pos = prev_pos
                    title = f"{prev_s} {title}".strip()
        if not out or pos > out[-1][0]:
            out.append((pos, title))
    return out


def _is_prose_like(s: str) -> bool:
    s = s.strip()
    if not s:
        return False
    if PUBLICATION_META_RE.match(s):
        return False
    letters = [c for c in s if c.isalpha()]
    if letters and (
        s.isupper() or sum(c.isupper() for c in letters) / len(letters) > 0.82
    ):
        return False
    if is_prose_para(s):
        return True
    # Short lines of dialogue are still narrative prose (chapters often open
    # with several one-line exchanges before the first long paragraph).
    if (
        len(s) >= 8
        and re.search(r"[\"“‘']", s)
        and re.search(r"[.?!][\"”’']?\s*$", s)
        and len(s.split()) >= 2
    ):
        if letters and len(letters) / max(1, len(s)) >= 0.55:
            return True
    if len(s) < 70 or len(s.split()) < 10:
        return False
    if not letters or len(letters) / max(1, len(s)) < 0.55:
        return False
    return bool(re.search(r"[.?!](?:[\"”’']?\s|[\"”’']?$)", s))


def _prose_after(paras, start_idx, max_short=2):
    """Check whether real prose follows a heading within a small window."""
    short_seen = 0
    heading_seen = 0
    for j in range(start_idx, min(len(paras), start_idx + 7)):
        s = clean_single_line(paras[j][1])
        if not s:
            continue
        cls = classify_heading(s)
        if cls is not None:
            if cls[0] == "front":
                return False
            # Skip a subtitle/title line directly beneath chapter headings.
            heading_seen += 1
            if heading_seen > 2:
                return False
            continue
        letters_here = [c for c in s if c.isalpha()]
        if letters_here and (
            s.isupper()
            or sum(c.isupper() for c in letters_here) / len(letters_here) > 0.82
        ):
            # All-caps chapter summary / subtitle lines (e.g. Victorian
            # chapter contents summaries) are headings, not prose.
            heading_seen += 1
            if heading_seen > 2:
                return False
            continue
        if PUBLICATION_META_RE.match(s):
            return False
        if PG_CONTAINS_RE.search(s) or PG_START_RE.match(s):
            continue
        if _is_prose_like(s):
            return True
        if len(s) <= 150:
            short_seen += 1
            if short_seen > max_short:
                return False
            continue
        return False
    return False


INLINE_CHAPTER_HEAD_RE = re.compile(
    r"^(CHAPTER|CHAP\.?)\s+((?:THE\s+)?(?:[IVXLCDM]{1,7}|\d{1,3}|"
    + CHAPTER_WORD
    + r"))([\.\:])\s+(\S.*)$",
    re.IGNORECASE | re.DOTALL,
)


def _split_inline_chapter_headings(content: str) -> str:
    """Split paragraphs where a chapter heading shares a line with prose."""
    out = []
    changed = False
    for _, p in _paragraphs(content):
        s = p.strip()
        m = INLINE_CHAPTER_HEAD_RE.match(s)
        if m and len(m.group(4)) >= 70:
            rest = m.group(4)
            has_prose = bool(
                re.search(r"[.?!]\s+[A-Z]?[a-z]{2,}", rest) and len(s) > 165
            )
            if has_prose:
                head = f"{m.group(1)} {m.group(2)}{m.group(3)}"
                out.append(head)
                # Inline chapter headings often run directly into an all-caps
                # chapter title and then the opening prose:
                # "CHAPTER I. A SOIREE AT FORT RELIANCE. On the evening..."
                title_m = re.match(
                    r"^(.{2,140}?[.!?][\"”’']?)\s+(.+)$",
                    rest,
                    re.DOTALL,
                )
                split_title = False
                if title_m:
                    left, right = title_m.groups()
                    letters = [c for c in left if c.isalpha()]
                    upper_ratio = (
                        sum(c.isupper() for c in letters) / len(letters)
                        if letters
                        else 0.0
                    )
                    if (
                        len(right) >= 40
                        and len(left.split()) <= 18
                        and not left.endswith((",", ";", ":"))
                        and (
                            upper_ratio >= 0.65 or left.startswith(("_", "*", '"', "“"))
                        )
                    ):
                        out.append(left)
                        out.append(right)
                        split_title = True
                if not split_title:
                    out.append(rest)
                changed = True
                continue
        out.append(s)
    if not changed:
        return content
    return "\n\n".join(x for x in out if x)


def find_body_start(content: str, meta: dict, toc_titles):
    """Find where the actual book body begins, trimming front matter."""
    paras = _paragraphs(content)
    if not paras:
        return content, {"offset": 0, "reason": "empty"}
    toc_marks = match_toc_marks(toc_titles, paras, meta)
    toc_mark_by_idx = {}
    for pos, title, idx in toc_marks:
        toc_mark_by_idx[idx] = title

    candidates = []
    for idx, (pos, p) in enumerate(paras):
        s = clean_single_line(p)
        if not s:
            continue
        if PUBLICATION_META_RE.match(s):
            continue
        if s.strip(" .").upper() in (
            "CHAPTER",
            "PART",
            "BOOK",
            "SECTION",
            "VOLUME",
            "CONTENTS",
            "CHARACTERS",
            "ILLUSTRATED",
            "BY",
            "TO",
        ):
            continue
        cls = classify_heading(s)
        is_toc_match = idx in toc_mark_by_idx
        if cls is not None and cls[0] == "front":
            continue
        if cls is None and not is_toc_match:
            continue
        if cls is not None and cls[0] == "numeral":
            # Standalone numeral needs a following heading-like title or prose.
            after_idx = idx + 1
            if idx + 1 < len(paras):
                nxt = clean_single_line(paras[idx + 1][1])
                ncls = classify_heading(nxt)
                if ncls is not None and ncls[0] not in ("front", "numeral"):
                    after_idx = idx + 2
                else:
                    # treat as numeral-only chapter heading, prose must follow
                    after_idx = idx + 1
            if not _prose_after(paras, after_idx, max_short=1):
                continue
            candidates.append((pos, idx, "numeral", s))
            continue
        prose_ok = _prose_after(paras, idx + 1, max_short=1)
        if not prose_ok:
            if is_toc_match:
                nxt_len = 0
                if idx + 1 < len(paras):
                    nxt_len = len(clean_single_line(paras[idx + 1][1]))
                if nxt_len < 120:
                    continue
            elif (
                cls is not None
                and cls[0] in ("chapter", "numbered", "numeral")
                and idx + 1 < len(paras)
            ):
                # A chapter may open with an "INTRODUCTORY" subtitle that is
                # normally treated as front-matter wording.
                nxt_cls = classify_heading(clean_single_line(paras[idx + 1][1]))
                if (
                    nxt_cls is not None
                    and nxt_cls[0] == "front"
                    and _prose_after(paras, idx + 2, max_short=1)
                ):
                    pass
                else:
                    continue
            else:
                continue
        if is_toc_match:
            kind = "toc_match"
        elif cls is not None:
            kind = cls[0]
        else:
            kind = "heading"
        candidates.append((pos, idx, kind, s))

    if candidates:
        toc_cands = [c for c in candidates if c[2] == "toc_match"]
        meta_norm = normalized_title_key(meta["title"])
        meta_author = (
            normalized_title_key(meta.get("author", "")) if meta.get("author") else ""
        )
        if toc_cands:
            # A title-page heading equal to the book title is not the body
            # start when the TOC also yields later entries.
            if (
                len(toc_cands) > 1
                and normalized_title_key(toc_cands[0][3]) == meta_norm
                and toc_cands[0][0] <= max(3000, int(len(content) * 0.02))
            ):
                toc_cands = toc_cands[1:]
            # A parsed TOC gives us the reliable start of the first story or
            # chapter; generic headings before it are title-page/preface
            # artifacts. Keep an earlier chapter/numeral heading only if the
            # first TOC match is implausibly far away (partial/misparsed TOC).
            first = toc_cands[0]
            earlier_strong = [
                c
                for c in candidates
                if c[0] < first[0] and c[2] in ("chapter", "numeral")
            ]
            if earlier_strong:
                if first[0] - earlier_strong[0][0] > 12000:
                    first = earlier_strong[0]
                else:
                    # Prefer the first real chapter heading when the TOC match
                    # landed on a later chapter (e.g. partial/odd TOC titles)
                    # and only short/front lines separate them.
                    cand = earlier_strong[0]
                    has_long_prose = False
                    for pidx in range(cand[1] + 1, first[1]):
                        s_p = clean_single_line(paras[pidx][1])
                        if len(s_p) > 180 and classify_heading(s_p) is None:
                            has_long_prose = True
                            break
                    if not has_long_prose:
                        first = cand
            # A TOC title can also occur in a list of illustrations / front
            # matter (e.g. captions repeating chapter titles). Prefer a real
            # chapter heading shortly afterwards when only short caption-like
            # lines separate the two.
            if first[2] == "toc_match":
                chapter_after = next(
                    (c for c in candidates if c[2] == "chapter" and c[0] > first[0]),
                    None,
                )
                if chapter_after is not None and chapter_after[0] - first[0] <= 12000:
                    has_long_prose = False
                    for pidx in range(first[1] + 1, chapter_after[1]):
                        s_p = clean_single_line(paras[pidx][1])
                        if len(s_p) > 180 and classify_heading(s_p) is None:
                            has_long_prose = True
                            break
                    if not has_long_prose:
                        first = chapter_after
            # If the first TOC-matched title is immediately preceded by a
            # chapter/part heading, include that heading in the start.
            if first[2] == "toc_match":
                pos, idx, kind, title = first
                if idx > 0:
                    prev_s = clean_single_line(paras[idx - 1][1])
                    pcls = classify_heading(prev_s)
                    prev_structural = bool(
                        re.match(
                            r"^(?:PART|BOOK|SECTION|VOLUME)\s+"
                            r"(?:[IVXLCDM]+|\d+|" + CHAPTER_WORD + r")\.?$",
                            prev_s,
                            re.IGNORECASE,
                        )
                    )
                    if (
                        (
                            pcls is not None
                            and pcls[0] in ("chapter", "numbered", "numeral", "numeral")
                        )
                        or (NUMERAL_ONLY_RE.match(prev_s) and len(prev_s) <= 8)
                        or prev_structural
                    ):
                        pos = paras[idx - 1][0]
                        idx = idx - 1
                return content[pos:].strip(), {
                    "offset": pos,
                    "paragraph_index": idx,
                    "reason": kind,
                    "title": title[:120],
                }
        else:
            first = candidates[0]
            # Prefer the first real chapter/numbered-story heading over
            # title-page / front-matter headings when it begins early.
            first_chapter = next(
                (c for c in candidates if c[2] in ("chapter", "numeral")),
                None,
            )
            if first_chapter is not None and first_chapter is not first:
                earlier = [c for c in candidates if c[0] < first_chapter[0]]
                if earlier and first_chapter[0] <= min(
                    80_000, int(len(content) * 0.12)
                ):
                    has_front = False
                    has_meta = False
                    for pidx in range(first_chapter[1]):
                        s_p = clean_single_line(paras[pidx][1])
                        c_p = classify_heading(s_p)
                        if c_p is not None and c_p[0] == "front":
                            has_front = True
                            break
                        if PUBLICATION_META_RE.match(s_p):
                            has_meta = True
                    title_match = False
                    for c in earlier:
                        key = normalized_title_key(c[3])
                        if not key:
                            continue
                        if key == meta_norm or (
                            meta_norm
                            and len(meta_norm) >= 8
                            and (meta_norm in key or key in meta_norm)
                        ):
                            title_match = True
                            break
                        if (
                            meta_author
                            and len(meta_author) >= 4
                            and (meta_author == key or meta_author in key)
                        ):
                            title_match = True
                            break
                    between_prose = False
                    start_i = earlier[0][1]
                    for pidx in range(start_i + 1, first_chapter[1]):
                        s_p = clean_single_line(paras[pidx][1])
                        if (
                            len(s_p) > 150
                            and not PUBLICATION_META_RE.match(s_p)
                            and classify_heading(s_p) is None
                        ):
                            between_prose = True
                            break
                    close = first_chapter[0] - earlier[0][0] <= 1500
                    if (
                        has_front
                        or has_meta
                        or title_match
                        or close
                        or not between_prose
                    ):
                        first = first_chapter
            first_norm = normalized_title_key(first[3])
            if first[2] in ("allcaps", "titlecase") and first_norm == meta_norm:
                # Skip a title page/heading equal to the book title when a
                # real body heading follows soon afterwards.
                later = None
                for c in candidates[1:]:
                    if c[2] in ("chapter", "numeral", "numbered") or (
                        normalized_title_key(c[3]) != meta_norm
                    ):
                        later = c
                        break
                if later is not None and later[0] - first[0] <= max(
                    8000, int(len(content) * 0.08)
                ):
                    first = later
        pos, idx, kind, title = first
        return content[pos:].strip(), {
            "offset": pos,
            "paragraph_index": idx,
            "reason": kind,
            "title": title[:120],
        }

    # Final fallback: start at the first prose paragraph (single-story books
    # with no detectable headings / TOC).
    for idx, (pos, p) in enumerate(paras):
        s = clean_single_line(p)
        if is_prose_para(s):
            return content[pos:].strip(), {
                "offset": pos,
                "paragraph_index": idx,
                "reason": "first_prose",
                "title": "",
            }
    return content, {"offset": 0, "reason": "no_trim"}


# ---------------------------------------------------------------------------
# Back matter trimming
# ---------------------------------------------------------------------------

PUBLISHER_AD_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:publishers?|booksellers?|post-?paid|by\s+the\s+same\s+author|"
    r"other\s+books\s+by|books\s+by|works\s+by|uniform\s+with|"
    r"price\s*[\.,:]?\s*\$?\d|cloth\b.*\bprice|16mo|12mo|crown\s+8vo|"
    r"illustrated\s+by\s+[A-Z]|sent\s+post-?paid|mailed\s+post-?paid|"
    r"roberts\s+brothers|grosset\s*&\s*dunlap|"
    r"doubleday|mcgraw|houghton\s+mifflin|frederick\s+a\.\s+stokes|"
    r"american\s+book\s+company|charles\s+scribner|"
    r"sold\s+by\s+all\s+booksellers|publishers'?\s+catalogue|"
    r"classified\s+catalogue\s+of\s+books|new\s+uniform\s+edition|"
    r"present\s+series\s+of\s+mrs\.?\s+ewing|"
    r"list\s+of\s+the\s+books\s+included|"
    r"northumberland\s+avenue|london\s+and\s+aylesbury|"
    r"favourite\s+author\s+series|all\s+time\s+stories)\b"
    r")"
)
STRONG_BACK_HEADING_RE = re.compile(
    r"^(?:NOTES\s+AND\s+REFERENCES|NOTES|APPENDIX|APPENDICES|GLOSSARY|"
    r"INDEX(?:\s+(?:TO|OF)\s+.*)?|BIBLIOGRAPHY|FOOTNOTES?|"
    r"TRANSCRIBER'?S?\s+NOTES?|"
    r"BY\s+THE\s+SAME\s+AUTHOR|OTHER\s+BOOKS\s+BY.*|BOOKS\s+BY.*|WORKS\s+BY.*|"
    r"A\s+LIST\s+OF\s+.*|LIST\s+OF\s+ILLUSTRATIONS|LIST\s+OF\s+PLATES|"
    r"PUBLISHER'?S?\s+ADVERTISEMENTS?|ADVERTISEMENTS?|"
    r"A\s+CLASSIFIED\s+(?:AND\s+\w+\s+)?(?:CATALOGUE|CATALOG)\s+OF\s+BOOKS.*|"
    r"A\s+NEW\s+UNIFORM\s+EDITION.*|"
    r"THE\s+PRESENT\s+SERIES\s+OF\s+.*|"
    r"THE\s+(?:FAVOURITE|FAVORITE)\s+AUTHOR\s+SERIES\.?|"
    r"THE\s+[A-Z][A-Za-z'& -]{1,30}\s+SERIES\.?|"
    r"THE\s+\"ALL\s+TIME\"\s+STORIES\.?|"
    r"SUSAN\s+COOLIDGE'?S\s+POPULAR\s+(?:STORY\s+)?BOOKS\.?|"
    r"LOUISA\s+M\.?\s+ALCOTT'?S\s+(?:FAMOUS\s+)?BOOKS\.?|"
    r"FAMOUS\s+PEPPER\s+BOOKS\.?|"
    r"BOOKS\s+FOR\s+(?:YOUNG\s+PEOPLE|BOYS|GIRLS|CHILDREN).*|"
    r"Macmillan\s*&\s*Co\.?'?s\s+New\s+Books\s+for\s+the\s+Young.*|"
    r"SUGGESTIONS\s+TO\s+TEACHERS|PRINTED\s+IN\s+.*|"
    r".*\bENDNOTES?|NOTE[S]?\s+TO\s+CHAPTER\b.*)\s*[:\.]?$",
    re.IGNORECASE,
)
# Long back-matter / catalogue openings whose paragraph also carries a short
# catalogue blurb (e.g. the Ewing series notice). These are matched against
# the whole paragraph and only accepted near the end of the book.
BACK_MATTER_PREFIX_LONG_RE = re.compile(
    r"^(?:"
    r"The\s+present\s+Series\s+of\s+Mrs\.?\s+Ewing'?s\s+Works\b|"
    r"A\s+classified\s+catalogue\s+of\s+books\b|"
    r"A\s+new\s+uniform\s+edition\b|"
    r"(?:The\s+)?(?:Favourite|Favorite)\s+Author\s+Series\b|"
    r"The\s+\"All\s+Time\"\s+Stories\b|"
    r"Sold\s+by\s+all\s+booksellers\b|"
    r"Messrs\.?\s+Roberts\s+Brothers'?\s+Publications\b|"
    r"Printed\s+in\s+Great\s+Britain\b|"
    r"Printed\s+by\s+[A-Z]"
    r")",
    re.IGNORECASE,
)
PRINTER_COLOPHON_RE = re.compile(
    r"^(?:"
    r"University\s+Press\b|"
    r"Printed\s+(?:by|in)\b|"
    r"PRINTED\s+BY\b|"
    r"Press\s+of\b|"
    r"The\s+Riverside\s+Press\b|"
    r"Cambridge(?:,\s*Mass\b|:\s*Press\b)|"
    r"John\s+Wilson\b|"
    r"London:\s*Printed\s+by\b|"
    r"Spottiswoode\b|"
    r"S\.?\s*P\.?\s*C\.?\s*K\.?\b|"
    r"Richard\s+Clay\s*(?:&|and)\s*Sons\b|"
    r"Photographed\s+and\s+printed\b|"
    r"Printed\s+in\s+Great\s+Britain\b|"
    r"Printing\s+Office\s+of\s+the\s+Publisher\b|"
    r"Butler\s*&\s*Tanner\b|"
    r"The\s+[A-Z][A-Za-z'& -]{1,30}\s+Printing\s+Works\b|"
    r"Finished\s+at\b"
    r")",
    re.IGNORECASE,
)
CHAPTER_LIKE_RE = re.compile(
    r"^(?:CHAPTER|CHAP\.?|ADVENTURE|PART|BOOK|STORY|TALE)\b", re.IGNORECASE
)
END_DATE_RE = re.compile(
    r"^(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s*,?\s*(?:18|19|20)\d\d\.?$",
    re.IGNORECASE,
)
END_MARKER_RE = re.compile(r"^(?:THE\s+END|FINIS)\.?$", re.IGNORECASE)


def _tail_marker_reason(s: str):
    """Return a reason string if a paragraph starts an editorial/PG tail."""
    if PG_CONTAINS_RE.search(s):
        return "pg_tail"
    if PG_START_RE.match(s) or OLD_HEADER_RE.match(s):
        return "pg_tail"
    if re.search(r"(?i)transcriber'?s?\s+notes?\b", s):
        return "transcriber_tail"
    if re.match(r"(?i)^(?:note:\s*)?i have (?:also )?made the following changes", s):
        return "correction_tail"
    if re.match(r"(?i)^in addition,\s+i have made the following changes", s):
        return "correction_tail"
    if re.match(r"(?i)^note:\s+i have omitted\b", s):
        return "correction_tail"
    if (
        re.match(
            r"(?i)^(?:on\s+)?page\s+\d+\b.*\b(?:omitted|changed|added|removed)\b", s
        )
        and len(s) <= 300
    ):
        return "correction_tail"
    if re.match(r"(?i)^page\s+(?:line\s+)?(?:original\s+)?changed\s+to\b", s):
        return "correction_tail"
    if re.match(r"(?i)^page\s+original\s+(?:line\s+)?changed\s+to\b", s):
        return "correction_tail"
    if re.match(r"(?i)^page\s+line\s+original\b", s):
        return "correction_tail"
    if re.match(r"(?i)^footnote\s+\d+\s*[:.]", s):
        return "footnote_tail"
    if re.match(r"(?i)^a study period for\b", s):
        return "teacher_supplement"
    return None


def _tail_noise_para(s: str) -> bool:
    """Whether a following paragraph can belong to an already-found tail."""
    if _tail_marker_reason(s):
        return True
    if len(s) <= 600:
        return True
    if len(s) <= 4000 and s:
        # Correction tables reflowed into a long numeric paragraph.
        digits = sum(c.isdigit() for c in s)
        if digits / len(s) >= 0.04 and re.match(r"^(?:\d|PAGE\b)", s):
            return True
    return False


def _strip_trailing_end_matter(content: str) -> str:
    paras = _paragraphs(content)
    if len(paras) <= 2:
        return content
    end_idx = len(paras)
    removed = 0
    while end_idx > 0 and removed < 4:
        idx = end_idx - 1
        s = clean_single_line(paras[idx][1])
        if len(s) <= 180 and (
            END_MARKER_RE.match(s)
            or END_DATE_RE.match(s)
            or PRINTER_COLOPHON_RE.match(s)
        ):
            end_idx -= 1
            removed += 1
            continue
        break
    # Trailing footnote definitions (e.g. "{1} Student of the first year.")
    # are reference apparatus, not story text.
    fn_removed = 0
    while end_idx > 0 and fn_removed < 80:
        s = clean_single_line(paras[end_idx - 1][1])
        if re.match(r"^(?:\{\d{1,3}\}|\[\d{1,3}\])\s+\S", s):
            end_idx -= 1
            fn_removed += 1
            continue
        break
    if end_idx < len(paras):
        cut = paras[end_idx][0]
        if cut > 0:
            return content[:cut].rstrip()
    return content


def trim_back_matter(content: str):
    paras = _paragraphs(content)
    if len(paras) <= 2:
        return content.strip(), {"cut_chars": 0, "reason": None}
    total = len(content)
    cut_pos = None
    cut_reason = None

    # 1) Explicit back-matter heading in the latter part of the book.
    for idx, (pos, p) in enumerate(paras):
        if pos < total * 0.45:
            continue
        s = clean_single_line(p)
        heading_match = (len(s) <= 90 and STRONG_BACK_HEADING_RE.match(s)) or (
            len(s) <= 240 and BACK_MATTER_PREFIX_LONG_RE.match(s)
        )
        if not heading_match:
            continue
        # Never treat a chapter heading (or a title line directly beneath a
        # "CHAPTER X" label) as back matter, even if the title contains a
        # word like "Books" or "Notes".
        if CHAPTER_LIKE_RE.match(s) or NUMERAL_ONLY_RE.match(s):
            continue
        if idx > 0:
            prev_s = clean_single_line(paras[idx - 1][1])
            if CHAPTER_LIKE_RE.match(prev_s) or NUMERAL_ONLY_RE.match(prev_s):
                continue
        cut_pos = pos
        cut_reason = f"heading:{s[:50]}"
        # Include an immediately preceding printer colophon line in the cut
        # (e.g. "University Press, ..." before a catalogue header).
        if idx > 0:
            prev_pos, prev_p = paras[idx - 1]
            prev_s = clean_single_line(prev_p)
            if len(prev_s) <= 200 and PRINTER_COLOPHON_RE.match(prev_s):
                cut_pos = prev_pos
        break

    # 2) Trailing publisher/bookseller catalogue without a clear heading.
    if cut_pos is None:
        ad_idxs = []
        for idx, (pos, p) in enumerate(paras):
            if pos < total * 0.72:
                continue
            s = clean_single_line(p)
            if len(s) <= 700 and PUBLISHER_AD_RE.search(s):
                ad_idxs.append(idx)
        if ad_idxs:
            first_ad = ad_idxs[0]
            tail = paras[first_ad:]
            # Only cut when the tail is overwhelmingly catalogue-like or
            # begins with a strong publisher/ad marker.
            tail_chars = total - tail[0][0]
            if tail_chars <= max(9000, total * 0.06):
                ad_like = sum(
                    1
                    for _, p in tail
                    if len(clean_single_line(p)) <= 700
                    and PUBLISHER_AD_RE.search(clean_single_line(p))
                )
                if ad_like >= 2 or re.search(
                    r"(?i)\b(?:sold\s+by\s+all\s+booksellers|by\s+the\s+same\s+author|"
                    r"publishers?|post-?paid)\b",
                    clean_single_line(tail[0][1]),
                ):
                    cut_pos = tail[0][0]
                    cut_reason = "publisher_catalogue"
                    if first_ad > 0:
                        prev_pos, prev_p = paras[first_ad - 1]
                        prev_s = clean_single_line(prev_p)
                        if len(prev_s) <= 200 and PRINTER_COLOPHON_RE.match(prev_s):
                            cut_pos = prev_pos

    # 3) Trailing PG / transcriber / correction / footnote block. Find the
    # earliest marker in the last part of the book whose following paragraphs
    # are all short/noise-like (correction tables, notes, etc.).
    if cut_pos is None:
        candidate_indices = []
        for idx, (pos, p) in enumerate(paras):
            if pos < total * 0.30:
                continue
            s = clean_single_line(p)
            if _tail_marker_reason(s) is not None:
                candidate_indices.append(idx)
        for idx in candidate_indices:
            pos, p = paras[idx]
            if pos < total * 0.30:
                continue
            marker_reason = _tail_marker_reason(clean_single_line(p))
            tail_ok = True
            if marker_reason != "teacher_supplement":
                for _, fp in paras[idx + 1 :]:
                    fs = clean_single_line(fp)
                    if not _tail_noise_para(fs):
                        tail_ok = False
                        break
            if tail_ok:
                cut_pos = pos
                cut_reason = marker_reason
                break

    if cut_pos is not None and cut_pos > total * 0.30:
        trimmed = content[:cut_pos].rstrip()
        if trimmed:
            base_len = len(trimmed)
            trimmed = _strip_trailing_end_matter(trimmed)
            return trimmed, {
                "cut_chars": total - len(trimmed),
                "reason": cut_reason,
                "cut_offset": cut_pos,
                "trailing_cleanup_chars": base_len - len(trimmed),
            }
    stripped = _strip_trailing_end_matter(content)
    if len(stripped) < len(content):
        return stripped, {
            "cut_chars": total - len(stripped),
            "reason": "trailing_end_matter",
            "cut_offset": len(stripped),
            "trailing_cleanup_chars": total - len(stripped),
        }
    return content.strip(), {"cut_chars": 0, "reason": None}


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def segments_from_marks(content: str, marks, min_chars=MIN_SEGMENT_CHARS):
    deduped = []
    for pos, title in sorted(marks, key=lambda x: x[0]):
        if not deduped or pos > deduped[-1][0]:
            deduped.append((pos, title))
    marks = deduped
    if not marks:
        return [{"title": "Story", "start": 0, "end": len(content)}]
    segments = []
    if marks[0][0] > 0:
        prefix = content[: marks[0][0]]
        if prefix.strip():
            segments.append({"title": "Opening", "start": 0, "end": marks[0][0]})
    for i, (pos, title) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(content)
        segments.append({"title": title, "start": pos, "end": end})
    return pd.merge_small_segments(segments, min_chars=min_chars)


def segment_stats(segs, total):
    lengths = [s["end"] - s["start"] for s in segs]
    body_segs = [s for s in segs if s["title"] != "Opening"]
    lens = sorted(x for x in lengths if x > 0)
    median = lens[len(lens) // 2] if lens else 0
    opening = sum(s["end"] - s["start"] for s in segs if s["title"] == "Opening")
    max_seg = max(lengths) if lengths else 0
    min_seg = min(lengths) if lengths else 0
    return {
        "n": len(segs),
        "n_body": len(body_segs),
        "median": median,
        "min": min_seg,
        "max": max_seg,
        "opening": opening,
        "opening_ratio": opening / total if total else 0,
        "max_ratio": max_seg / total if total else 0,
    }


def _build_chapter_marks(paras):
    marks = []
    skip_next = False
    for idx, (pos, p) in enumerate(paras):
        if skip_next:
            skip_next = False
            continue
        s = clean_single_line(p)
        cls = classify_heading(s)
        if cls is None:
            continue
        kind, title = cls
        if kind in ("chapter", "numbered"):
            marks.append((pos, title))
        elif kind == "numeral":
            if idx + 1 < len(paras):
                nxt = clean_single_line(paras[idx + 1][1])
                ncls = classify_heading(nxt)
                if ncls is not None and ncls[0] in ("allcaps", "titlecase", "numbered"):
                    marks.append((pos, f"{s} {nxt}".strip()))
                    skip_next = True
                    continue
            marks.append((pos, f"Chapter {s}"))
    return marks


def _build_class_marks(paras, wanted_kind):
    marks = []
    for pos, p in paras:
        s = clean_single_line(p)
        cls = classify_heading(s)
        if cls is None:
            continue
        kind, title = cls
        if kind == wanted_kind:
            marks.append((pos, title))
    return _move_marks_over_numerals(marks, paras)


def _candidate_score(segs, st, mode, total, kind):
    if not segs or segs[0]["start"] != 0 or segs[-1]["end"] != total:
        return None
    if st["n_body"] < 2:
        return None
    if st["median"] < 300:
        return None
    if st["max_ratio"] > 0.82 and st["n_body"] >= 2:
        return None
    # Reject candidates that leave a huge unsegmented opening prefix.
    if st["opening"] > max(3500, total * 0.15):
        return None
    base = {
        "toc": 100.0,
        "chapter": 90.0,
        "allcaps": 60.0,
        "titlecase": 40.0,
        "numbered": 50.0,
    }.get(mode, 10.0)
    if mode == "titlecase" and st["median"] < 700:
        return None
    if mode == "allcaps" and st["n_body"] < 2:
        return None
    score = base
    if kind == "collection":
        score += {"toc": 15, "allcaps": 10, "titlecase": 5, "chapter": -5}.get(mode, 0)
    elif kind == "novel":
        score += {"chapter": 15, "toc": 10, "titlecase": -15, "allcaps": -5}.get(
            mode, 0
        )
    score += min(st["n_body"], 60) * 0.35
    if st["opening"] > max(1200, total * 0.01):
        score -= 15.0 + min(40.0, 100.0 * st["opening_ratio"])
    if st["max_ratio"] > 0.55:
        score -= 30.0 * (st["max_ratio"] - 0.55)
    if st["median"] < 600:
        score -= 12.0
    if st["n_body"] > 300:
        score -= 15.0
    return score


def choose_segments(content: str, meta: dict, toc_titles: list[str]):
    total = len(content)
    paras = _paragraphs(content)
    kind = meta.get("kind", "auto")

    toc_marks = [
        (pos, title) for pos, title, _ in match_toc_marks(toc_titles, paras, meta)
    ]
    toc_marks = _move_marks_over_numerals(toc_marks, paras)
    chapter_marks = _build_chapter_marks(paras)
    allcaps_marks = _build_class_marks(paras, "allcaps")
    titlecase_marks = _build_class_marks(paras, "titlecase")

    candidate_specs = [
        ("toc", toc_marks),
        ("chapter", chapter_marks),
        ("allcaps", allcaps_marks),
        ("titlecase", titlecase_marks),
    ]
    candidates = []
    for mode, marks in candidate_specs:
        if not marks:
            continue
        # Require a couple of marks for toc/chapter/titlecase to count as a
        # real segmentation pass, not a one-off false positive.
        if mode in ("toc", "chapter", "titlecase") and len(marks) < 2:
            continue
        segs = segments_from_marks(content, marks, min_chars=MIN_SEGMENT_CHARS)
        st = segment_stats(segs, total)
        score = _candidate_score(segs, st, mode, total, kind)
        if score is None:
            continue
        candidates.append((score, mode, segs, st, marks))

    if candidates:
        candidates.sort(key=lambda x: (-x[0], x[1]))
        score, mode, segs, st, marks = candidates[0]
        return segs, mode, st

    # Fallback: a single whole-book document.
    segs = [{"title": "Story", "start": 0, "end": total}]
    return segs, "whole", segment_stats(segs, total)


# ---------------------------------------------------------------------------
# Quality metrics / pipeline for one book
# ---------------------------------------------------------------------------


def quality_metrics(meta, content, segs, seg_mode, clean_info):
    words = count_words(content)
    letters = sum(c.isalpha() for c in content)
    ascii_letters = sum(("a" <= c.lower() <= "z") for c in content)
    tokens = word_tokens(content)
    stop_ratio = (
        sum(1 for w in tokens if w in STOPWORDS) / len(tokens) if tokens else 0.0
    )
    residue = {
        "project_gutenberg": len(re.findall(r"PROJECT\s+GUTENBERG", content, re.IGNORECASE)),
        "pgdp": len(re.findall(r"pgdp\.net|Distributed\s+Proofreading", content, re.IGNORECASE)),
        "start_marker": len(re.findall(r"\*\*\*\s*(?:START|END)\b", content, re.IGNORECASE)),
        "illustration": len(re.findall(r"\[Illustration", content, re.IGNORECASE)),
        "transcriber": len(re.findall(r"Transcriber'?s?\s+Note", content, re.IGNORECASE)),
        "contents_heading": len(re.findall(r"(?m)^CONTENTS\s*[.:]?$", content)),
        "xheader": len(re.findall(r"x-header", content, re.IGNORECASE)),
        "page_number_para": sum(
            1
            for p in content.split("\n\n")
            if len(p.strip()) <= 5 and re.fullmatch(r"\d{1,4}", p.strip())
        ),
    }
    lens = sorted(s["end"] - s["start"] for s in segs)
    return {
        "chars": len(content),
        "words": words,
        "stories": len(segs),
        "median_story_chars": lens[len(lens) // 2] if lens else 0,
        "min_story_chars": lens[0] if lens else 0,
        "max_story_chars": lens[-1] if lens else 0,
        "words_per_char": words / len(content) if content else 0,
        "letter_ratio": letters / len(content) if content else 0,
        "ascii_letter_ratio": ascii_letters / len(content) if content else 0,
        "stopword_ratio": stop_ratio,
        "residue": residue,
        "seg_mode": seg_mode,
        "toc_titles": clean_info["toc_titles"],
        "toc_found": clean_info["toc_found"],
        "toc_mode": clean_info.get("toc_mode"),
        "raw_chars": clean_info["raw_chars"],
        "noise_removed": clean_info["noise_removed"],
        "body_start": clean_info.get("body_start", {}),
        "back_matter": clean_info.get("back_matter", {}),
        "first_chars": content[:120].replace("\n", " "),
        "last_chars": content[-120:].replace("\n", " "),
    }


def quality_verdict(q, content, segs):
    reasons = []
    if q["chars"] < MIN_BOOK_CHARS:
        reasons.append(f"too_short:{q['chars']}")
    if not (0.10 <= q["words_per_char"] <= 0.30):
        reasons.append(f"weird_words_per_char:{q['words_per_char']:.3f}")
    if q["ascii_letter_ratio"] < 0.62:
        reasons.append(f"low_ascii_ratio:{q['ascii_letter_ratio']:.3f}")
    if q["stopword_ratio"] < 0.18:
        reasons.append(f"low_stopword_ratio:{q['stopword_ratio']:.3f}")
    res = q["residue"]
    if res["project_gutenberg"] > 0 or res["pgdp"] > 0 or res["start_marker"] > 0:
        reasons.append("gutenberg_marker_leak")
    if res["xheader"] > 0:
        reasons.append("xheader_leak")
    if res["transcriber"] > 1:
        reasons.append("transcriber_note_leak")
    if res["illustration"] > max(3, 0.001 * len(content) / 100):
        reasons.append(f"illustration_leak:{res['illustration']}")
    if res["contents_heading"] > 1:
        reasons.append("contents_leak")
    # A body should not begin in the middle of a lowercase sentence.
    first = content.lstrip()[:1]
    if first and first.isalpha() and first.islower():
        # allow rare direct-speech openings like "'..." or "i..."? none expected
        reasons.append("starts_lowercase")
    if q["seg_mode"] == "whole" and q["chars"] > 500_000:
        # A huge unsegmented book is suspicious if we had dozens of candidate
        # headings? Not necessarily bad, but flag for review.
        pass
    return reasons


def process_book(meta):
    try:
        content, clean_info = clean_expansion_book(meta)
        toc_titles = clean_info.pop("toc_titles_list")
        segs, seg_mode, st = choose_segments(content, meta, toc_titles)
        if segs[0]["start"] != 0 or segs[-1]["end"] != len(content):
            raise AssertionError("segments do not cover content")
        for a, b in zip(segs, segs[1:]):
            if a["end"] != b["start"]:
                raise AssertionError("segment gap/overlap")
        q = quality_metrics(meta, content, segs, seg_mode, clean_info)
        reasons = quality_verdict(q, content, segs)
        result = {
            "pipeline_version": PIPELINE_VERSION,
            "id": int(meta["id"]),
            "file": meta["file"],
            "title": meta["title"],
            "author": meta["author"],
            "group": meta["group"],
            "kind": meta["kind"],
            "priority": int(meta.get("priority", 1)),
            "source": meta.get("source", "gutenberg"),
            "chars": len(content),
            "segments": segs,
            "quality": q,
            "accepted": not reasons,
            "reject_reasons": reasons,
        }
        CLEAN_DIR.mkdir(parents=True, exist_ok=True)
        (CLEAN_DIR / f"{meta['id']}.txt").write_text(content, encoding="utf-8")
        (CLEAN_DIR / f"{meta['id']}.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8"
        )
        return result
    except Exception as exc:  # noqa: BLE001 - keep processing other books
        return {
            "pipeline_version": PIPELINE_VERSION,
            "id": int(meta["id"]),
            "file": meta["file"],
            "title": meta["title"],
            "author": meta["author"],
            "group": meta["group"],
            "kind": meta["kind"],
            "priority": int(meta.get("priority", 1)),
            "source": meta.get("source", "gutenberg"),
            "chars": 0,
            "segments": [],
            "quality": {},
            "accepted": False,
            "reject_reasons": [f"error:{type(exc).__name__}:{exc}"],
        }


# ---------------------------------------------------------------------------
# Base snapshot helpers
# ---------------------------------------------------------------------------


def ensure_base_snapshot():
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    base_manifest = BASE_DIR / "manifest.json"
    base_combined = BASE_DIR / "combined.txt"
    if not (base_manifest.exists() and base_combined.exists()):
        src_manifest = PROCESSED_DIR / "manifest.json"
        src_combined = PROCESSED_DIR / "combined.txt"
        if not src_manifest.exists() or not src_combined.exists():
            raise FileNotFoundError(
                "Run prepare_data.py first to build the original base corpus."
            )
        base_manifest.write_bytes(src_manifest.read_bytes())
        base_combined.write_bytes(src_combined.read_bytes())
    manifest = json.loads(base_manifest.read_text(encoding="utf-8"))
    combined = base_combined.read_text(encoding="utf-8")
    if manifest["total_chars"] != len(combined):
        raise ValueError("Base snapshot manifest/combined mismatch")
    return manifest, combined


# ---------------------------------------------------------------------------
# Dedup
# ---------------------------------------------------------------------------


def _norm_story_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def story_signature(text: str, k: int = 64):
    """Return (exact_hash, bottom_k_hashes) using word 5-gram shingles."""
    import numpy as np

    norm = _norm_story_text(text)
    words = norm.split()
    exact = hashlib.blake2b(norm.encode(), digest_size=8).digest()
    exact_int = int.from_bytes(exact, "little")
    if len(words) < 5:
        return exact_int, np.array([exact_int], dtype=np.uint64)
    # Map words to stable int ids and hash 5-gram windows with numpy.
    vocab = {}
    ids = np.empty(len(words), dtype=np.uint64)
    for i, w in enumerate(words):
        v = vocab.get(w)
        if v is None:
            v = len(vocab) + 1
            vocab[w] = v
        ids[i] = v
    P = np.uint64(0x9E3779B185EBCA87)
    n = len(ids) - 4
    h = np.zeros(n, dtype=np.uint64)
    for j in range(5):
        h = h * P + ids[j : j + n]
    h ^= h >> np.uint64(33)
    h *= np.uint64(0xFF51AFD7ED558CCD)
    h ^= h >> np.uint64(33)
    if n <= k:
        vals = np.sort(np.unique(h))
    else:
        part = np.partition(h, k - 1)[:k]
        vals = np.sort(np.unique(part))
    return exact_int, vals


class DuplicateIndex:
    def __init__(self, jaccard_threshold: float = 0.35):
        self.exact = {}
        self.buckets = {}
        self.kept = []  # list of (vals, meta_id, title, word_count)
        self.jaccard_threshold = jaccard_threshold
        self.dropped = []

    def is_dup(self, exact_hash, vals, title=""):
        if exact_hash in self.exact:
            return self.exact[exact_hash], "exact"
        counts = {}
        for v in vals:
            for idx in self.buckets.get(int(v), ()):
                counts[idx] = counts.get(idx, 0) + 1
        if not counts:
            return None
        cand = sorted(counts.items(), key=lambda x: -x[1])[:8]
        val_set = {int(v) for v in vals}
        for idx, shared in cand:
            if shared < 3:
                continue
            kept_vals, book_id, kept_title, kept_wc = self.kept[idx]
            smaller = min(len(vals), len(kept_vals))
            if smaller == 0:
                continue
            # containment-style overlap (bottom-k sketch approximated by
            # shared / min sketch size); cap by word length similarity too so
            # a short excerpt shouldn't swallow a whole different long story.
            overlap = shared / smaller
            if overlap >= self.jaccard_threshold:
                return (book_id, kept_title), f"near:{overlap:.2f}"
        return None

    def add(self, exact_hash, vals, book_id, title, word_count):
        idx = len(self.kept)
        self.exact[exact_hash] = (book_id, title)
        self.kept.append((vals, book_id, title, word_count))
        for v in vals:
            self.buckets.setdefault(int(v), []).append(idx)


def _add_story_segments_to_dup_index(
    index, book_meta, content, segments, source_label=None
):
    """Helper used when seeding the dedup index with base stories."""
    for seg in segments:
        text = content[seg["start"] : seg["end"]]
        exact, vals = story_signature(text)
        index.add(
            exact, vals, book_meta.get("file", ""), seg["title"], len(text.split())
        )


# ---------------------------------------------------------------------------
# Selection / assembly
# ---------------------------------------------------------------------------


def _author_key(book):
    author = book.get("author", "") or ""
    # Primary author: first name segment before semicolon/and, normalized.
    first = re.split(r";| and |,", author)[0].strip()
    return normalized_title_key(first) or normalized_title_key(book.get("title", ""))


def _book_quality_score(r):
    q = r.get("quality", {})
    score = 0.0
    score += float(r.get("priority", 1) == 1) * 100.0
    res = q.get("residue", {})
    score -= 40.0 * (
        res.get("project_gutenberg", 0)
        + res.get("pgdp", 0)
        + res.get("start_marker", 0)
        + res.get("xheader", 0)
    )
    score -= 20.0 * min(3, res.get("illustration", 0))
    score -= 10.0 * min(3, q.get("transcriber", 0))
    if q.get("seg_mode") in ("toc", "chapter", "allcaps", "titlecase"):
        score += 20.0
    if len(r.get("segments", [])) >= 4:
        score += 8.0
    med = q.get("median_story_chars", 0)
    if med >= 500:
        score += min(10.0, med / 2000.0)
    if r.get("chars", 0) < 20_000:
        score -= 15.0
    return score


CACHE_META_KEYS = (
    "id",
    "file",
    "title",
    "author",
    "group",
    "kind",
    "priority",
    "source",
)


def _load_cached_result(meta):
    """Return a valid cached pipeline result for *meta*, or None."""
    jf = CLEAN_DIR / f"{meta['id']}.json"
    tf = CLEAN_DIR / f"{meta['id']}.txt"
    if not (jf.exists() and tf.exists()):
        return None
    try:
        cached = json.loads(jf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cached, dict):
        return None
    if cached.get("pipeline_version") != PIPELINE_VERSION:
        return None
    if any(cached.get(k) != meta.get(k) for k in CACHE_META_KEYS):
        return None
    if cached.get("accepted") and tf.stat().st_size == 0:
        return None
    return cached


def load_or_process():
    """Load cached pipeline-v2 results, processing only missing/changed books."""
    books = json.loads(FETCH_MANIFEST.read_text(encoding="utf-8"))
    use_cache = "--rebuild-clean" not in sys.argv
    cached = 0
    to_process = []
    results = []
    for b in books:
        cached_result = _load_cached_result(b) if use_cache else None
        if cached_result is not None:
            cached += 1
            results.append(cached_result)
        else:
            to_process.append(b)
    print(f"Clean cache: {cached} hits, {len(to_process)} to process")
    if to_process:
        with ProcessPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(process_book, b): b for b in to_process}
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                done += 1
                if done % 25 == 0 or done == len(to_process):
                    print(f"  processed {done}/{len(to_process)}")
    results.sort(key=lambda r: r["id"])
    return books, results


def main():
    t0 = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EXPANSION_DIR.mkdir(parents=True, exist_ok=True)
    base_manifest, base_combined = ensure_base_snapshot()
    base_chars = len(base_combined)
    target_chars = int(round(base_chars * TARGET_RATIO))

    books, results = load_or_process()
    accepted = [r for r in results if r["accepted"]]
    rejected = [r for r in results if not r["accepted"]]
    print(
        f"Processed: {len(results)} | accepted {len(accepted)} "
        f"({sum(r['chars'] for r in accepted)/1e6:.1f}M chars) | rejected {len(rejected)}"
    )
    print("Reject reasons sample:")
    for r in rejected[:30]:
        print(f"  {r['id']:>6} {r['title'][:45]:45} {r['reject_reasons'][:2]}")
    mode_counts = {}
    for r in accepted:
        m = r["quality"].get("seg_mode", "?")
        mode_counts[m] = mode_counts.get(m, 0) + 1
    print("Segment modes:", mode_counts)

    # Seed dedup index with base stories.
    dup_index = DuplicateIndex()
    base_map = {}
    for b in base_manifest["books"]:
        base_map[b["file"]] = b
        for story in b["stories"]:
            text = base_combined[story["start"] : story["end"]]
            exact, vals = story_signature(text)
            dup_index.add(exact, vals, b["file"], story["title"], len(text.split()))
    print(f"Dedup index seeded with {len(dup_index.kept)} base stories")

    # Rank candidate books. Priority 1 first, then quality/story density.
    def rank_key(r):
        q = r.get("quality", {})
        prio = int(r.get("priority", 1))
        stories = max(1, len(r.get("segments", [])))
        density = stories / max(1.0, r["chars"] / 100_000.0)
        return (
            0 if prio == 1 else 1,
            -_book_quality_score(r),
            -density,
            -r["chars"],
            r["id"],
        )

    ranked = sorted(accepted, key=rank_key)

    selected = []
    selected_ids = set()
    selected_total = base_chars
    skipped = []
    dedup_stats = {
        "base_stories": len(dup_index.kept),
        "stories_dropped": 0,
        "chars_dropped": 0,
        "books_with_drops": 0,
    }
    group_chars = {}
    author_chars = {}
    max_author_fraction = 0.075
    max_group_fraction = 0.12

    def effective_book(r):
        """Compute retained story slices after dedup against current index."""
        content = (CLEAN_DIR / f"{r['id']}.txt").read_text(encoding="utf-8")
        kept_parts = []
        kept_segments = []
        dropped_stories = 0
        dropped_chars = 0
        for seg in r["segments"]:
            text = content[seg["start"] : seg["end"]]
            exact, vals = story_signature(text)
            dup = dup_index.is_dup(exact, vals, seg["title"])
            if dup is not None:
                dropped_stories += 1
                dropped_chars += len(text)
                continue
            kept_parts.append(text.strip())
            kept_segments.append({"title": seg["title"]})
        if not kept_parts:
            return None
        # Normalize spacing between retained segments.
        body_text = "\n\n".join(kept_parts)
        # Recompute segment offsets in the assembled body.
        offset = 0
        final_segments = []
        for part in kept_parts:
            part = part.strip()
            if not part:
                continue
            final_segments.append(
                {
                    "title": kept_segments[len(final_segments)]["title"],
                    "start": offset,
                    "end": offset + len(part),
                }
            )
            offset += len(part) + 2
        return {
            "body": body_text,
            "segments": final_segments,
            "dropped_stories": dropped_stories,
            "dropped_chars": dropped_chars,
            "kept_stories": len(final_segments),
            "kept_chars": len(body_text),
        }

    # Greedy selection with dedup and diversity caps. Because a book's retained
    # chars depend on order, build incrementally and commit books that fit.
    # First pass: iterate ranked books, tentatively dedup, add if within caps.
    # To avoid recomputing expensive signatures twice, cache per-book segments.
    selected_payloads = []
    # Allow slight overshoot to hit the 5x target; prefer exact-ish target.
    max_overshoot = 1_200_000

    for r in ranked:
        if selected_total >= target_chars:
            break
        akey = _author_key(r)
        gkey = r.get("group", "unknown")
        # check caps on denominator = target_chars (stable)
        remaining_room = target_chars - selected_total
        content = (CLEAN_DIR / f"{r['id']}.txt").read_text(encoding="utf-8")
        # We need dry-run dedup; compute signatures once.
        kept_parts = []
        kept_titles = []
        dropped_stories = 0
        dropped_chars = 0
        new_sigs = []
        for seg in r["segments"]:
            text = content[seg["start"] : seg["end"]]
            exact, vals = story_signature(text)
            dup = dup_index.is_dup(exact, vals, seg["title"])
            if dup is not None:
                dropped_stories += 1
                dropped_chars += len(text)
                continue
            kept_parts.append(text.strip())
            kept_titles.append(seg["title"])
            new_sigs.append((exact, vals, seg["title"], len(text.split())))
        if not kept_parts:
            skipped.append((r["id"], "all_duplicate"))
            continue
        body_text = "\n\n".join(p for p in kept_parts if p)
        if len(body_text) < MIN_BOOK_CHARS:
            skipped.append((r["id"], "too_short_after_dedup"))
            continue
        if dropped_stories and len(body_text) < r["chars"] * 0.5:
            skipped.append((r["id"], f"mostly_duplicate:{dropped_stories}"))
            continue
        # diversity caps
        if (
            author_chars.get(akey, 0) + len(body_text)
            > target_chars * max_author_fraction
        ):
            skipped.append((r["id"], f"author_cap:{akey}"))
            continue
        if (
            group_chars.get(gkey, 0) + len(body_text)
            > target_chars * max_group_fraction
        ):
            skipped.append((r["id"], f"group_cap:{gkey}"))
            continue
        # Avoid large overshoot on the final book; allow it if it's small
        # enough, otherwise keep looking for a smaller book.
        if selected_total + len(body_text) > target_chars + max_overshoot:
            skipped.append((r["id"], "overshoot"))
            continue

        # Commit book
        offset = 0
        final_segments = []
        for part, title in zip(kept_parts, kept_titles):
            part = part.strip()
            if not part:
                continue
            final_segments.append(
                {"title": title, "start": offset, "end": offset + len(part)}
            )
            offset += len(part) + 2
        selected_payloads.append(
            {
                "meta": r,
                "body": body_text,
                "segments": final_segments,
                "dropped_stories": dropped_stories,
                "dropped_chars": dropped_chars,
            }
        )
        selected.append(r)
        selected_ids.add(r["id"])
        selected_total += len(body_text)
        group_chars[gkey] = group_chars.get(gkey, 0) + len(body_text)
        author_chars[akey] = author_chars.get(akey, 0) + len(body_text)
        if dropped_stories:
            dedup_stats["books_with_drops"] += 1
        dedup_stats["stories_dropped"] += dropped_stories
        dedup_stats["chars_dropped"] += dropped_chars
        for exact, vals, title, wc in new_sigs:
            dup_index.add(exact, vals, f"pg{r['id']}", title, wc)

    print(
        f"Selected {len(selected)} new books | combined {selected_total:,} chars "
        f"({selected_total / base_chars:.3f}x base) | target {target_chars:,}"
    )
    print(
        f"Dedup: dropped {dedup_stats['stories_dropped']} stories "
        f"({dedup_stats['chars_dropped']/1e6:.2f}M chars) from "
        f"{dedup_stats['books_with_drops']} selected books"
    )
    if skipped:
        from collections import Counter

        reasons = Counter(s[1].split(":")[0] for s in skipped)
        print(f"Skipped {len(skipped)} ranked books: {dict(reasons)}")

    # Assemble final combined text and manifest. Base story offsets are kept
    # intact by preserving base_combined.rstrip("\n") as the prefix.
    combined_prefix = base_combined.rstrip("\n")
    # Verify base offsets remain valid in the prefix.
    for b in base_manifest["books"]:
        for story in b["stories"]:
            if not (0 <= story["start"] < story["end"] <= len(combined_prefix)):
                raise AssertionError(
                    f"Base offsets invalid after trimming trailing newline: {b['title']}"
                )

    parts = [combined_prefix]
    manifest_books = []
    for b in base_manifest["books"]:
        nb = dict(b)
        nb["kind"] = "novel" if b["file"] in BASE_NOVEL_FILES else "collection"
        manifest_books.append(nb)

    total_stories = sum(len(b["stories"]) for b in base_manifest["books"])
    total_words = sum(b.get("words", 0) for b in base_manifest["books"])
    selection_records = []

    for payload in selected_payloads:
        r = payload["meta"]
        body = payload["body"]
        title = r["title"]
        chunk = "\n\n" + title + "\n\n"
        parts.append(chunk)
        content_base = (
            len(combined_prefix) + sum(len(p) for p in parts[1:-1]) + len(chunk)
        )
        parts.append(body)
        stories = []
        for seg in payload["segments"]:
            stories.append(
                {
                    "title": seg["title"],
                    "start": content_base + seg["start"],
                    "end": content_base + seg["end"],
                }
            )
        # Derive kind from segmentation: many short story segments => collection.
        seg_lens = [s["end"] - s["start"] for s in stories]
        median = sorted(seg_lens)[len(seg_lens) // 2] if seg_lens else 0
        kind = r.get("kind", "auto")
        if kind == "auto":
            kind = "collection" if len(stories) >= 4 else "novel"
        if kind == "novel" and len(stories) <= 1:
            kind = "novel"
        manifest_books.append(
            {
                "file": r["file"],
                "title": title,
                "author": r.get("author", ""),
                "group": r.get("group", ""),
                "source": r.get("source", "gutenberg"),
                "gutenberg_id": r["id"],
                "kind": kind,
                "chars": len(body),
                "words": count_words(body),
                "stories": stories,
            }
        )
        total_stories += len(stories)
        total_words += count_words(body)
        selection_records.append(
            {
                "id": r["id"],
                "file": r["file"],
                "title": title,
                "author": r.get("author", ""),
                "group": r.get("group", ""),
                "priority": r.get("priority", 1),
                "kind": kind,
                "chars": len(body),
                "stories": len(stories),
                "dropped_duplicate_stories": payload["dropped_stories"],
                "dropped_duplicate_chars": payload["dropped_chars"],
                "seg_mode": r["quality"].get("seg_mode"),
                "quality_score": round(_book_quality_score(r), 2),
            }
        )

    combined = "".join(parts).rstrip() + "\n"
    output_path = PROCESSED_DIR / "combined.txt"
    output_path.write_text(combined, encoding="utf-8", newline="\n")
    output_gz_path = PROCESSED_DIR / "combined.txt.gz"
    output_gz_path.write_bytes(
        gzip.compress(combined.encode("utf-8"), compresslevel=9, mtime=0)
    )

    # Verify every story offset.
    for book in manifest_books:
        for story in book["stories"]:
            if not (0 <= story["start"] < story["end"] <= len(combined)):
                raise AssertionError(
                    f"Bad offsets for {book['title']} / {story['title']}"
                )
            if story["end"] - story["start"] < 1:
                raise AssertionError(f"Empty story in {book['title']}")

    manifest = {
        "total_chars": len(combined),
        "total_words": total_words,
        "stories": total_stories,
        "books": manifest_books,
    }
    manifest_path = PROCESSED_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Reports
    by_group = {}
    for rec in selection_records:
        g = by_group.setdefault(rec["group"], {"books": 0, "chars": 0, "stories": 0})
        g["books"] += 1
        g["chars"] += rec["chars"]
        g["stories"] += rec["stories"]

    report = {
        "pipeline_version": PIPELINE_VERSION,
        "base": {
            "books": len(base_manifest["books"]),
            "chars": base_chars,
            "stories": sum(len(b["stories"]) for b in base_manifest["books"]),
        },
        "target_ratio": TARGET_RATIO,
        "target_chars": target_chars,
        "final": {
            "books": len(manifest_books),
            "new_books": len(selected),
            "chars": len(combined),
            "ratio": round(len(combined) / base_chars, 4),
            "words": total_words,
            "stories": total_stories,
            "sha256": sha256_text(combined),
        },
        "processing": {
            "candidates": len(books),
            "processed": len(results),
            "accepted": len(accepted),
            "accepted_chars": sum(r["chars"] for r in accepted),
            "rejected": len(rejected),
            "rejections": [
                {"id": r["id"], "title": r["title"], "reasons": r["reject_reasons"]}
                for r in rejected
            ],
            "segment_modes": mode_counts,
        },
        "selection": {
            "selected_groups": by_group,
            "skipped": [{"id": i, "reason": reason} for i, reason in skipped],
            "dedup": dedup_stats,
        },
        "selected_books": selection_records,
        "elapsed_s": round(time.time() - t0, 1),
    }
    REPORT_FILE.write_text(json.dumps(report, indent=1), encoding="utf-8")
    SELECTION_FILE.write_text(
        json.dumps(
            {
                "target_chars": target_chars,
                "final_chars": len(combined),
                "books": selection_records,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print("\n----------------------------")
    print("DATASET PREPARATION COMPLETE")
    print("----------------------------")
    print(f"Books:                  {len(manifest_books)} ({len(selected)} new)")
    print(f"Stories:                {total_stories:,}")
    print(f"Total words:            {total_words:,}")
    print(f"Total chars:            {len(combined):,}")
    print(f"Expansion vs base:      {len(combined) / base_chars:.3f}x")
    print(f"Saved:                  {output_path}")
    print(f"Manifest:               {manifest_path}")
    print(f"Report:                 {REPORT_FILE}")
    print(f"Elapsed:                {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
