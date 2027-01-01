"""
Dataset preparation for TinyTale.

Cleans and combines a broad English-language public-domain corpus of fairy
tales, folk tales, classic children's fiction and adventure novels into a
single story-aware corpus.

Cleaning pipeline (per book):
  1. strip BOM, normalize CRLF
  2. cut Project Gutenberg front/back matter via START/END markers and remove
     the trailing Gutenberg footer when present
  3. cut book-specific front matter (title page, contents, preface) at an
     anchor
  4. cut book-specific back matter (notes/references, transcriber notes,
     glossaries, illustration lists, publisher catalogues) at an anchor
  5. optional raw block filters (e.g. remove indented Aesop morals/verse)
  6. reflow wrapped lines into clean paragraphs
  7. strip noise paragraphs: illustration/picture captions, footnotes,
     bracketed source attributions, decorative separators, standalone page
     numbers, transcriber notes, source attribution lines
  8. normalize typography: curly quotes -> ASCII, dashes -> hyphen, ligatures
     and accented Latin letters -> ASCII, drop markup / HTML / footnote markers
  9. collapse runs of spaces/blank lines and strip line edges
 10. segment each book into stories at detected story headings or TOC titles

Writes:
  data/processed/combined.txt  — cleaned, headed corpus
  data/processed/manifest.json — book/story character offsets used by split_data.py
"""

import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# Original baseline (git HEAD data/processed/combined.txt) for the expansion report.
ORIGINAL_CHARS = 1_319_666

# ---------------------------------------------------------------------------
# Book registry (56 public-domain English-language books)
# ---------------------------------------------------------------------------

BOOKS = [
    # --- Original seven collections --------------------------------------
    {
        "file": "aesop.txt",
        "title": "Aesop's Fables",
        "start": r"^THE FOX AND THE GRAPES\s*$",
        "start_occ": "last",
        "end": r"^ILLUSTRATIONS\s*$",
        "segment": "allcaps",
        "strip_indented_blocks": True,
    },
    {
        "file": "english_fairy_tales.txt",
        "title": "English Fairy Tales",
        "start": r"^TOM TIT TOT\s*$",
        "end": r"^THE ENGLISH FAIRY TALES\s*\n\s*ARE NOW CLOSED",
        "segment": "allcaps",
        "require_prev_punct": True,
    },
    {
        "file": "the_fairy_book.txt",
        "title": "The Fairy Book",
        "start": r"^THE\s*\n\s*SLEEPING BEAUTY IN THE WOOD",
        "end": r"^(?:THE END\.|BOOKS BY)\s*$",
        "segment": "toc",
        "toc": {"mode": "plain", "start": r"^CONTENTS\.$"},
        "toc_fuzzy": True,
    },
    {
        "file": "celtic_fairy_tales.txt",
        "title": "Celtic Fairy Tales",
        "start": r"^CONNLA AND THE FAIRY MAIDEN\s*$",
        "end": r"^(?:MAN OR WOMAN BOY OR GIRL|NOTES AND REFERENCES)",
        "segment": "allcaps",
    },
    {
        "file": "more_english_fairy_tales.txt",
        "title": "More English Fairy Tales",
        "start": r"^The Pied Piper\s*$",
        "end": r"^Notes and References\s*$",
        "segment": "titlecase",
    },
    {
        "file": "household_tales.txt",
        "title": "Household Tales (Grimm)",
        "start": r"^1 The Frog-King, or Iron Henry\s*$",
        "segment": "regex",
        "heading_re": r"^(?:\d{1,3}\s+[A-Z]|Legend\s+\d+\s+[A-Z])",
        "exclude_re": r"^(?:FIRST|SECOND|THIRD|FOURTH)\s+STORY\b",
        "extra_noise_re": [r"^Children's Legends$"],
    },
    {
        "file": "andersen_27200.txt",
        "title": "Andersen's Fairy Tales",
        "start": r"^A STORY\s*$",
        "segment": "toc",
        "toc": {
            "mode": "plain",
            "start": r"^CONTENTS$",
            "stop": r"^A STORY$",
        },
        "toc_fuzzy": True,
    },
    # --- Andrew Lang's coloured Fairy Books ------------------------------
    {
        "file": "blue.txt",
        "title": "The Blue Fairy Book",
        "start": r"^THE BRONZE RING\s*$",
        "segment": "allcaps",
        "exclude_re": r"^THE SONG OF THE WESTERN FAIRIES$",
    },
    {
        "file": "red.txt",
        "title": "The Red Fairy Book",
        "start": r"^THE TWELVE DANCING PRINCESSES\s*$",
        "segment": "allcaps",
        "allow_period": True,
        "exclude_re": (
            r"^(?:FIRST|SECOND|THIRD|FOURTH)\s+STORY\b"
            r"|^JACK SELLS THE COW\.?$"
            r"|^WONDERFUL GROWTH OF THE BEANSTALK\.?$"
            r"|^THE HEN THAT LAYS GOLDEN EGGS\.?$"
            r"|^THE MONEY BAGS\.?$"
            r"|^THE TALKING HARP\.?$"
            r"|^THE GIANT BREAKS HIS NECK\.?$"
        ),
    },
    {
        "file": "green.txt",
        "title": "The Green Fairy Book",
        "start": r"^THE BLUE BIRD\s*$",
        "segment": "allcaps",
        "extra_noise_re": [
            r"^Spanish Tradition\.$",
            r"^La Princesse Pimprenella et Le Prince Romarin\.$",
            r"^Le Prince Muguet et la Princesse Zaza\.$",
        ],
    },
    {
        "file": "yellow.txt",
        "title": "The Yellow Fairy Book",
        "start": r"^THE CAT AND THE MOUSE IN PARTNERSHIP\s*$",
        "segment": "allcaps",
    },
    {
        "file": "grey.txt",
        "title": "The Grey Fairy Book",
        "start": r"^Donkey Skin\s*$",
        "end": r"^End of The Grey Fairy Book\.\s*$",
        "segment": "titlecase",
        "allow_period": True,
    },
    {
        "file": "violet.txt",
        "title": "The Violet Fairy Book",
        "start": r"^A TALE OF THE TONTLAWALD\s*$",
        "segment": "allcaps",
        "allow_period": True,
    },
    {
        "file": "crimson.txt",
        "title": "The Crimson Fairy Book",
        "start": r"^Lovely Ilonka\s*$",
        "segment": "titlecase",
        "allow_period": True,
    },
    {
        "file": "brown.txt",
        "title": "The Brown Fairy Book",
        "start": r"^What the Rose did to the Cypress\b",
        "segment": "titlecase",
        "allow_period": True,
        "min_ratio": 0.34,
    },
    {
        "file": "pink.txt",
        "title": "The Pink Fairy Book",
        "start": r"^The Cat.s Elopement\s*$",
        "segment": "titlecase",
    },
    {
        "file": "orange.txt",
        "title": "The Orange Fairy Book",
        "start": r"^\s*The Story of the Hero Makoma\s+From the Senna",
        "segment": "titlecase",
    },
    {
        "file": "olive.txt",
        "title": "The Olive Fairy Book",
        "start": r"^_?MADSCHUN_?\s*$",
        "end": r"^(?:Transcriber|End of (?:the )?Project Gutenberg)",
        "segment": "allcaps",
    },
    {
        "file": "lilac.txt",
        "title": "The Lilac Fairy Book",
        "start": r"^The Shifty Lad\s*$",
        "segment": "titlecase",
        "allow_period": True,
        "extra_heading_re": [r"^'Moti'$"],
        "extra_noise_re": [
            r"^(?:West Highland Tales|A Pushto Story|Australian Folk Tale)\.?$",
        ],
    },
    # --- Other fairy/folk collections ------------------------------------
    {
        "file": "arabian_lang.txt",
        "title": "The Arabian Nights Entertainments",
        "start": r"^The Arabian Nights\s*$",
        "segment": "titlecase",
    },
    {
        "file": "indian_fairy.txt",
        "title": "Indian Fairy Tales",
        "start": r"^The Lion and the Crane\s*$",
        "end": r"^Notes and References\s*$",
        "segment": "titlecase",
        "allow_period": True,
        "min_ratio": 0.34,
    },
    {
        "file": "punjab.txt",
        "title": "Tales of the Punjab",
        "start": r"^SIR BUZZ\s*$",
        "end": r"^NOTES TO TALES\s*$",
        "segment": "allcaps",
        "combine": True,
    },
    {
        "file": "scottish_fairy.txt",
        "title": "The Scottish Fairy Book",
        "start": r"^THOMAS THE RHYMER\s*$",
        "end": r"^(?:GLOSSARY|Transcriber)",
        "segment": "allcaps",
    },
    {
        "file": "irish_yeats.txt",
        "title": "Fairy and Folk Tales of the Irish Peasantry",
        "start": r"^THE TROOPING FAIRIES\.\s*$",
        "end": r"^NOTES\.?\s*$",
        "segment": "toc",
        "toc": {
            "mode": "indented",
            "start": r"^CONTENTS\.?$",
            "stop": r"^(?:NOTES|INTRODUCTION)\b",
        },
        "toc_fuzzy": True,
        "protected_extra_titles": ["A LAMENTATION"],
        "extra_noise_re": [
            r"^GLOSSARY\.--",
            r"^[A-Z][A-Z.'\-]*(?:\s+[A-Z][A-Z.'\-]*){1,7}\.?$",
            r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\.$",
            r"^[A-Z][A-Z.'\- ]+['’][Ss]\s+\"[^\"]+\"\.?$",
            r"^(?:An?\s+[A-Z][a-z]+\s+(?:Ballad|Tale|Story))\.$",
            r"^\[(?:I found it hard|This song is supposed|These trout stories|There is hardly a village)",
        ],
        "drop_sections": [
            {"start": r"(?i)^THE TROOPING FAIRIES\.?$", "end": r"(?i)^THE FAIRIES\.?$"},
            {
                "start": r"(?i)^CHANGELINGS\.?$",
                "end": r"(?i)^THE BREWERY OF EGG-SHELLS\.?$",
            },
            {"start": r"(?i)^THE MERROW\.?$", "end": r"(?i)^THE SOUL CAGES\.?$"},
            {
                "start": r"(?i)^THE SOLITARY FAIRIES\.?$",
                "end": r"(?i)^THE LEPRACAUN; OR, FAIRY SHOEMAKER\.?$",
            },
            {
                "start": r"(?i)^THE BANSHEE\.?$",
                "end": r"(?i)^HOW THOMAS CONNOLLY MET THE BANSHEE\.?$",
            },
            {"start": r"(?i)^GHOSTS\.?$", "end": r"(?i)^A DREAM\.?$"},
            {
                "start": r"(?i)^WITCHES, FAIRY DOCTORS\.?$",
                "end": r"(?i)^BEWITCHED BUTTER \(DONEGAL\)\.?$",
            },
            {
                "start": r"(?i)^T'YEER-NA-N-OGE\.?$",
                "end": r"(?i)^THE LEGEND OF O'DONOGHUE\.?$",
            },
            {
                "start": r"(?i)^SAINTS, PRIESTS\.?$",
                "end": r"(?i)^THE PRIEST'S SOUL\.?$",
            },
            {"start": r"(?i)^GIANTS\.?$", "end": r"(?i)^THE GIANT'S STAIRS\.?$"},
            {"start": r"(?i)^THE DEVIL\.?$", "end": r"(?i)^THE DEMON CAT\.?$"},
            {
                "start": r"(?i)^KINGS, QUEENS, PRINCESSES, EARLS, ROBBERS\.?$",
                "end": r"(?i)^THE TWELVE WILD GEESE\.?$",
            },
        ],
    },
    {
        "file": "irish_stephens.txt",
        "title": "Irish Fairy Tales (Stephens)",
        "start": r"^THE STORY OF TUAN MAC CAIRILL\s*$",
        "segment": "allcaps",
        "allow_period": True,
    },
    {
        "file": "japanese_ozaki.txt",
        "title": "Japanese Fairy Tales (Ozaki)",
        "start": r"^MY LORD BAG OF RICE\s*$",
        "end": r"^THE END\.\s*$",
        "segment": "allcaps",
    },
    {
        "file": "japanese_grace.txt",
        "title": "Japanese Fairy Tales (Grace James)",
        "start": r"^GREEN WILLOW\s*$",
        "end": r"^Transcriber['’]s note:",
        "segment": "toc",
        "toc": {
            "mode": "numbered",
            "start": r"^CONTENTS$",
            "stop": r"^LIST OF ILLUSTRATIONS$",
        },
        "extra_noise_re": [r"^[IVXLC]+$"],
    },
    {
        "file": "mabinogion.txt",
        "title": "The Mabinogion",
        "start": r"^THE LADY OF THE FOUNTAIN\s*$",
        "end": r"^FOOTNOTES\s*$",
        "segment": "allcaps",
    },
    {
        "file": "dulac.txt",
        "title": "Edmund Dulac's Fairy-Book",
        "start": r"^SNEGOROTCHKA\s*$",
        "start_occ": "1",
        "segment": "allcaps",
        "combine": True,
    },
    {
        "file": "all_nations.txt",
        "title": "Fairy Tales of All Nations",
        "start": r"^SNOW-WHITE AND ROSY-RED\.\s*$",
        "end": r"^THE END\.\s*$",
        "segment": "allcaps",
        "allow_period": True,
        "combine": True,
    },
    {
        "file": "perrault.txt",
        "title": "The Tales of Mother Goose",
        "start": r"^CINDERELLA, OR THE LITTLE GLASS SLIPPER\.\s*$",
        "end": r"^NOTE\.\s*$",
        "segment": "allcaps",
        "allow_period": True,
    },
    {
        "file": "happy_prince.txt",
        "title": "The Happy Prince and Other Tales",
        "start": r"^\s*The Happy Prince\.\s*$",
        "end": r"^\s*Printed by BALLANTYNE",
        "segment": "titlecase",
        "allow_period": True,
    },
    {
        "file": "potter.txt",
        "title": "The Great Big Treasury of Beatrix Potter",
        "start": r"^THE TALE OF\s*\n\s*PETER RABBIT\s*$",
        "segment": "toc",
        "toc": {
            "mode": "raw_lines",
            "start": r"^CONTENTS$",
            "stop": r"^THE TALE OF\s*$",
        },
    },
    # --- The Junior Classics ---------------------------------------------
    {
        "file": "junior1.txt",
        "title": "The Junior Classics, Volume 1",
        "start": r"^MANABOZHO, THE MISCHIEF-MAKER\s*$",
        "segment": "allcaps",
        "drop_sections": [
            {
                "start": r"^AESOP'S FABLES$",
                "end": r"^THE TOWN MOUSE AND THE COUNTRY MOUSE$",
            },
        ],
    },
    {
        "file": "junior4.txt",
        "title": "The Junior Classics, Volume 4",
        "start": r"^THE STORY OF KING ARTHUR\s*$",
        "start_occ": "last",
        "segment": "allcaps",
        "drop_sections": [
            {
                "start": r"^THE STORY OF KING ARTHUR$",
                "end": r"^OF ARTHUR'S BIRTH AND HOW HE BECAME KING$",
            },
            {
                "start": r"^THE MABINOGION$",
                "end": r"^KYNON'S ADVENTURE AT THE FOUNTAIN$",
            },
            {
                "start": r"^TALES FROM EARLY ENGLISH CHRONICLES$",
                "end": r"^THE ADVENTURES OF KING HORN$",
            },
            {
                "start": r"^TALES TOLD BY CHAUCER'S CANTERBURY PILGRIMS$",
                "end": r"^THE OLD WOMAN AND THE KNIGHT$",
            },
            {
                "start": r"^TALES FROM FRENCH AND ITALIAN CHRONICLES$",
                "end": r"^OGIER THE DANE$",
            },
            {
                "start": r"^THE SPANISH CHRONICLE OF THE CID$",
                "end": r"^WHY DON SANCHO ATTACKED HIS NEIGHBORS$",
            },
            {"start": r"^TALES OF ROBIN HOOD$", "end": r"^ROBIN HOOD AND THE KNIGHT$"},
            {
                "start": r"^DON QUIXOTE DE LA MANCHA$",
                "end": r"^AN INTRODUCTION TO THAT SPANISH GENTLEMAN$",
            },
        ],
    },
    {
        "file": "junior5.txt",
        "title": "The Junior Classics, Volume 5",
        "start": r"^THE ARABIAN NIGHTS\s*$",
        "segment": "allcaps",
        "drop_sections": [
            {
                "start": r"^THE ARABIAN NIGHTS$",
                "end": r"^ALI BABA AND THE FORTY THIEVES$",
            },
            {"start": r"^ROBINSON CRUSOE$", "end": r"^ROBINSON CRUSOE IS SHIPWRECKED$"},
            {
                "start": r"^GULLIVER'S TRAVELS$",
                "end": r"^GULLIVER IS SHIPWRECKED AND SWIMS FOR HIS LIFE$",
            },
            {
                "start": r"^THE PLAYS OF SHAKESPEARE$",
                "end": r"^A MIDSUMMER-NIGHTS DREAM$",
            },
            {
                "start": r"^PILGRIM'S PROGRESS\b",
                "end": r"^CHRISTIAN STARTS ON HIS JOURNEY$",
            },
            {"start": r"^IVANHOE AND GUY MANNERING$", "end": r"^IVANHOE$"},
            {
                "start": r"^THE STARTLING ADVENTURES OF BARON MUNCHAUSEN$",
                "end": r"^AN ADVENTURE WITH A LION AND A CROCODILE$",
            },
        ],
    },
    # --- Classic children's / adventure novels ---------------------------
    {
        "file": "alice.txt",
        "title": "Alice's Adventures in Wonderland",
        "start": r"^CHAPTER I\.\s*$",
        "end": r"^THE END\s*$",
        "segment": "regex",
        "heading_re": r"^CHAPTER [IVXLC]+\.",
    },
    {
        "file": "looking_glass.txt",
        "title": "Through the Looking-Glass",
        "start": r"^CHAPTER I\.\s*$",
        "end": r"^THE END\s*$",
        "segment": "regex",
        "heading_re": r"^CHAPTER [IVXLC]+\.",
        "min_chars": 1,
    },
    {
        "file": "anne_gables.txt",
        "title": "Anne of Green Gables",
        "start": r"^CHAPTER I\. Mrs\. Rachel Lynde Is Surprised\s*$",
        "segment": "regex",
        "heading_re": r"^CHAPTER [IVXLC]+\.",
    },
    {
        "file": "black_beauty.txt",
        "title": "Black Beauty",
        "start": r"^Part I\s*$",
        "segment": "regex",
        "heading_re": r"^\d{2}\s+[A-Z]",
    },
    {
        "file": "gulliver.txt",
        "title": "Gulliver's Travels",
        "start": r"^PART I\. A VOYAGE TO LILLIPUT\.\s*$",
        "end": r"^FOOTNOTES:\s*$",
        "segment": "regex",
        "heading_re": r"^(?:PART [IVX]+\. .*|CHAPTER [IVXLC]+\.)$",
        "combine": True,
    },
    {
        "file": "jungle_book.txt",
        "title": "The Jungle Book",
        "start": r"^Mowgli.s Brothers\s*$",
        "segment": "toc",
        "toc_titles": [
            "Mowgli's Brothers",
            "Kaa's Hunting",
            '"Tiger! Tiger!"',
            "The White Seal",
            '"Rikki-Tikki-Tavi"',
            "Toomai of the Elephants",
            "Her Majesty's Servants",
        ],
    },
    {
        "file": "second_jungle.txt",
        "title": "The Second Jungle Book",
        "start": r"^HOW FEAR CAME\s*$",
        "segment": "toc",
        "toc_titles": [
            "HOW FEAR CAME",
            "THE MIRACLE OF PURUN BHAGAT",
            "LETTING IN THE JUNGLE",
            "THE UNDERTAKERS",
            "THE KING'S ANKUS",
            "QUIQUERN",
            "RED DOG",
            "THE SPRING RUNNING",
        ],
    },
    {
        "file": "lilith.txt",
        "title": "Lilith",
        "start": r"^CHAPTER I\. THE LIBRARY\s*$",
        "end": r"^\s*\*Chapter\s+\d+",
        "segment": "regex",
        "heading_re": r"^[Cc][Hh][Aa][Pp][Tt][Ee][Rr] [IVXLC]+\.",
    },
    {
        "file": "little_women.txt",
        "title": "Little Women",
        "start": r"^CHAPTER ONE\s*$",
        "segment": "regex",
        "heading_re": r"^CHAPTER [A-Z]+\b",
    },
    {
        "file": "peter_pan.txt",
        "title": "Peter Pan",
        "start": r"^Chapter I\.\s*$",
        "end": r"^THE END\s*$",
        "segment": "regex",
        "heading_re": r"^Chapter [IVXLC]+\.",
    },
    {
        "file": "phantastes.txt",
        "title": "Phantastes",
        "start": r"^CHAPTER I\s*$",
        "segment": "regex",
        "heading_re": r"^CHAPTER [IVXLC]+\s*$",
    },
    {
        "file": "princess_curdie.txt",
        "title": "The Princess and Curdie",
        "start": r"^CHAPTER I\.\s*$",
        "end": r"^THE END\.\s*$",
        "segment": "regex",
        "heading_re": r"^CHAPTER [IVXLC]+\.$",
    },
    {
        "file": "princess_goblin.txt",
        "title": "The Princess and the Goblin",
        "start": r"^CHAPTER 1\s*$",
        "segment": "regex",
        "heading_re": r"^CHAPTER \d+\s*$",
    },
    {
        "file": "robinson.txt",
        "title": "Robinson Crusoe",
        "start": r"^CHAPTER I\. START IN LIFE\s*$",
        "segment": "regex",
        "heading_re": r"^CHAPTER [IVXLC]+\.",
    },
    {
        "file": "secret_garden.txt",
        "title": "The Secret Garden",
        "start": r"^CHAPTER I\.\s*$",
        "end": r"^THE END\s*$",
        "segment": "regex",
        "heading_re": r"^CHAPTER [IVXLC]+\b\.?",
    },
    {
        "file": "treasure_island.txt",
        "title": "Treasure Island",
        "start": r"^PART ONE--The Old Buccaneer\s*$",
        "segment": "regex",
        "heading_re": r"^[IVXLC]+\s+[\"A-Z]",
    },
    {
        "file": "water_babies.txt",
        "title": "The Water-Babies",
        "start": r"^CHAPTER I\s*$",
        "segment": "regex",
        "heading_re": r"^CHAPTER [IVXLC]+(?:\s+AND LAST)?\s*$",
    },
    {
        "file": "wind_willows.txt",
        "title": "The Wind in the Willows",
        "start": r"^I\.\s*\nTHE RIVER BANK\s*$",
        "segment": "regex",
        "heading_re": r"^[IVX]+\.\s",
    },
    {
        "file": "winnie.txt",
        "title": "Winnie-the-Pooh",
        "start": r"^\s*CHAPTER I\s*$",
        "end": r"^\s*Printed in Canada\b",
        "segment": "regex",
        "heading_re": r"^CHAPTER [IVXLC]+\s*$",
    },
    {
        "file": "wizard_oz.txt",
        "title": "The Wonderful Wizard of Oz",
        "start": r"^\s*Chapter I\s*$",
        "segment": "regex",
        "heading_re": r"^Chapter [IVXLC]+ ",
    },
]


# ---------------------------------------------------------------------------
# Cleaning primitives
# ---------------------------------------------------------------------------

START_MARKER = re.compile(
    r"\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*{3}",
    re.IGNORECASE | re.DOTALL,
)
END_MARKER = re.compile(
    r"\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*{3}",
    re.IGNORECASE | re.DOTALL,
)
GUTENBERG_FOOTER_RE = re.compile(r"(?im)^[ \t]*End of (?:the )?Project Gutenberg\b.*$")

ILLUSTRATION_RE = re.compile(
    r"^\[(?:Illustration|Illustrated|Image|Picture|Plate|Photograph|Figure|Frontispiece|Decorat)\b",
    re.IGNORECASE,
)
FOOTNOTE_PARA_RE = re.compile(
    r"^(?:\[\s*(?:\d{1,4}|Footnote\b|FN#?\d*|Note\b|\*)|\(\d{1,2}\)\s+\S"
    r"|\d{1,4}\s*\(return\)\s*\[|FOOTNOTES?\s*:?\s*$|\[\s*Transcriber)",
    re.IGNORECASE,
)
BRACKET_PARA_RE = re.compile(r"^\[[^\[\]]{1,300}\][.!?]?$")
PAGE_NUMBER_RE = re.compile(r"^[0-9]{1,4}\.?$|^[ivxlcdm]{1,5}\.$", re.IGNORECASE)
STAR_SEPARATOR_RE = re.compile(r"^[\s*]+$")
OTHER_SEPARATOR_RE = re.compile(r"^[\s\-=~_.]{3,}$")
PAREN_ATTRIBUTION_RE = re.compile(r"^\([^()]{1,160}\)\.?$")

_NAME_PART = r"[A-Z][A-Za-z0-9.'\-]*"
_NAME_PARTICLE = r"(?:de|da|del|des|di|du|la|le|van|von|the|of|and)"
_AUTHOR_NAME = rf"{_NAME_PART}(?:\s+(?:{_NAME_PART}|{_NAME_PARTICLE})){{0,7}}\.?"
ATTRIBUTION_RE = re.compile(
    r"^(?:"
    r"(?i:(?:Adapted|Retold|Translated|Taken|Abridged))\b.{0,160}"
    r"|(?i:by)\s+(?:(?i:the)\s+)?(?:(?:Sir|Lady|Mr\.|Mrs\.|Miss|Dr\.)\s+)?"
    rf"{_AUTHOR_NAME}"
    rf"|(?i:from)\s+(?:(?i:the)\s+)?(?:'[^']{{1,140}}'|{_AUTHOR_NAME})[^.!?]{{0,100}}"
    r")$"
)
SOURCE_LINE_RE = re.compile(
    r"^(?:"
    r".*\b(?:M[aä]hrchen|M[Aa]hrchen|Märchen|Marchen|Malirchen|Contes|F[ée]es"
    r"|Biblioth[eè]que|Cuentos|Populars|Catalans|Sicilianische|Japanische"
    r"|Griechtsche|Gonzenbach|Leipzig|Engelmann|Kletke|Hahn|Asbj[oø]rnsen"
    r"|Asbjornsen|Moe|Afanasief|Afanasyev|Ralston|Tolstoi|Grimm|Milan"
    r"|Southey|Deulin|Sebillot|Caylus|Fenelon|Maspons|Maspous|Labros"
    r"|Barcelona|Libreria|Brauns)\b.*"
    r"|(?:[A-Z][A-Za-z' -]{0,40}\s+)?Folk[- ]?Tale\.?"
    r")$"
)
INLINE_ATTRIBUTION_RE = re.compile(
    r"^(?P<title>[A-Z][^.!?\n]{2,110}?)\s{2,}"
    r"(?:From|Adapted from|Retold by|Translated by|Taken from)\b.*$"
)

CHAR_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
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
        "\u2032": "'",
        "\u2033": '"',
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

FOOTNOTE_MARK_RE = re.compile(
    r"\[\*\]|\[\s*\d{1,4}\s*\]"
    r"|\[(?:Footnote|Transcriber)(?:[^\[\]]|\[[^\[\]]*\])*\]"
    r"|\[FN#[^\]]*\]|\[Illustration[^\]]*\]",
    re.IGNORECASE,
)
PAREN_MARK_RE = re.compile(r"\(\d{1,2}\)")
EMPTY_BRACKETS_RE = re.compile(r"\[\s*\]")
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>\n]{0,40}>")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
MIN_SEGMENT_CHARS = 180

EXCLUDED_HEADINGS = {
    "THE END",
    "THE END.",
    "END",
    "ILLUSTRATIONS",
    "ILLUSTRATIONS.",
    "LIST OF ILLUSTRATIONS",
    "CONTENTS",
    "CONTENTS.",
    "FOOTNOTES",
    "FOOTNOTES.",
    "INDEX",
    "GLOSSARY",
    "NOTES",
    "NOTE",
    "NOTE.",
    "PREFACE",
    "PREFACE.",
    "APPENDIX",
    "INTRODUCTION",
    "INTRODUCTION.",
    "TRANSCRIBER'S NOTE",
    "TRANSCRIBER'S NOTES",
}


def read_book(path):
    return path.read_text(encoding="utf-8", errors="ignore")


def cut_gutenberg_markers(text):
    """Cut everything outside the START/END Gutenberg markers."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    start = START_MARKER.search(text)
    end = END_MARKER.search(text)
    if not start:
        raise ValueError("Could not find START marker.")
    if not end or end.start() <= start.end():
        raise ValueError("Could not find END marker.")
    body = text[start.end() : end.start()]
    # Older Gutenberg files include a plain-text footer just before the
    # *** END *** marker. Drop it so it never leaks into the corpus.
    footer = GUTENBERG_FOOTER_RE.search(body)
    if footer:
        body = body[: footer.start()]
    return body


def select_match(matches, occurrence):
    if not matches:
        raise ValueError("No match")
    if occurrence == "first":
        return matches[0]
    if occurrence == "last":
        return matches[-1]
    idx = int(occurrence)
    if idx < 0:
        idx = len(matches) + idx
    if not (0 <= idx < len(matches)):
        raise ValueError(f"Occurrence index {occurrence} out of range ({len(matches)})")
    return matches[idx]


def cut_front_matter(text, regex, occurrence="first"):
    matches = list(re.finditer(regex, text, re.MULTILINE))
    if not matches:
        raise ValueError(f"No start-anchor match: {regex!r}")
    return text[select_match(matches, occurrence).start() :]


def cut_back_matter(text, regex, occurrence="first"):
    matches = list(re.finditer(regex, text, re.MULTILINE))
    if not matches:
        raise ValueError(f"No end-anchor match: {regex!r}")
    return text[: select_match(matches, occurrence).start()]


def strip_indented_blocks(text):
    """Drop indented standalone blocks (Aesop morals and embedded verse)."""
    kept = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        first = lines[0]
        if first[:1] in (" ", "\t"):
            continue
        kept.append("\n".join(lines))
    return "\n\n".join(kept)


def reflow(text):
    blocks = re.split(r"\n\s*\n", text)
    paras = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if lines:
            paras.append(" ".join(lines))
    return "\n\n".join(paras)


def _title_key(text):
    text = normalize_typography(text)
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def strip_dropped_sections(text, specs):
    """Remove editorial section introductions by paragraph range."""
    paragraphs = text.split("\n\n")
    for spec in specs or []:
        start_re = re.compile(spec["start"])
        end_re = re.compile(spec["end"])
        start_idx = None
        for i, paragraph in enumerate(paragraphs):
            if start_re.match(paragraph.strip()):
                start_idx = i
                break
        if start_idx is None:
            raise ValueError(f"Dropped section start not found: {spec['start']!r}")
        end_idx = None
        for i in range(start_idx + 1, len(paragraphs)):
            if end_re.match(paragraphs[i].strip()):
                end_idx = i
                break
        if end_idx is None:
            raise ValueError(f"Dropped section end not found: {spec['end']!r}")
        del paragraphs[start_idx:end_idx]
    return "\n\n".join(paragraphs)


def is_credit_line(s):
    """Return True for standalone author/source credit lines."""
    s = s.strip()
    if not s or len(s) > 180:
        return False
    if re.match(r"^Anonymous\.?$", s):
        return True

    # "From ..." / "FROM ..." source lines.
    if re.match(r"(?i)^from\s+", s):
        if len(s.split()) > 16:
            return False
        m = re.match(
            r"(?i:from)\s+(?:(?i:the)\s+)?(?:'[^']{1,140}'|[A-Z][A-Za-z'\-]+)",
            s,
        )
        if m:
            rest = s[m.end() :]
            if not re.search(r"[;!?]", rest):
                words = re.findall(r"[A-Za-z][A-Za-z'\-]*", rest)
                allowed = {
                    "by",
                    "par",
                    "the",
                    "of",
                    "de",
                    "du",
                    "des",
                    "la",
                    "le",
                    "les",
                    "d",
                    "l",
                    "ll",
                    "dd",
                    "esq",
                    "ma",
                    "ph",
                }
                if all(w[0].isupper() or w.lower() in allowed for w in words):
                    if s.endswith(".") or rest.strip() == "" or len(words) <= 1:
                        return True

    # "By <author>" attribution lines.
    if re.match(r"(?i)^by\s+", s):
        if len(s.split()) <= 14:
            m = re.match(
                r"(?i:by)\s+(?:(?i:the)\s+)?"
                r"(?:(?:Mme|Madame|Mdme|Mlle|Mdlle|Mr|Mrs|Miss|Dr|Sir|Lady)\.?\s+)?"
                r"(?:d'|de |du |la |le |van |von )?[A-Z][A-Za-z'\-]+",
                s,
            )
            if m:
                rest = s[m.end() :]
                if not re.search(r"[;!?]", rest):
                    words = re.findall(r"[A-Za-z][A-Za-z.'\-]*", rest)
                    allowed = {
                        "de",
                        "da",
                        "del",
                        "des",
                        "du",
                        "la",
                        "le",
                        "les",
                        "van",
                        "von",
                        "of",
                        "d",
                        "l",
                        "ll",
                        "dd",
                        "esq",
                    }
                    if all(
                        w[0].isupper() or w.rstrip(".").lower() in allowed
                        for w in words
                    ):
                        return True

    # Standalone author credits such as "Madame d'Aulnoy."
    if re.match(
        r"^(?:Mme|Madame|Mdme|Mlle|Mdlle)\.?\s+"
        r"(?:d'|de |du |la |le )?[A-Z][A-Za-z'\-]+"
        r"(?:\s+[A-Z][A-Za-z'\-]+){0,4}\.?$",
        s,
    ):
        return True

    # French source credits with "par"/"Par", e.g.
    # "La bonne petite Souris, par Madame d'Aulnoy."
    if len(s.split()) <= 12 and re.match(
        r"^(?:(?:(?:La|Le|Les|Un|Une)\s+|L')\S[^.!?]{0,90}[.,]\s+)?"
        r"(?:Par|par)\s+(?:Mme|Madame|Mdme|Mlle|Mdlle|M\.|[A-Z]).*$",
        s,
    ):
        return True

    # Foreign title followed by a French credit: "Gracieuse et Percinet. Mdme. d'Aulnoy."
    if len(s.split()) <= 12 and re.match(
        r"^[A-Z][^.!?]{1,90}\.\s+(?:Mme|Madame|Mdme|Mlle|Mdlle)\.?\s+"
        r"(?:d'|de |la |le )?[A-Z][A-Za-z'\-]+",
        s,
    ):
        return True

    # Quoted source credits: "'Swahili Tales,' by Edward Steere."
    if len(s.split()) <= 14 and re.match(
        r"^'[^']{1,140},?'\s+(?:by|par)\s+"
        r"(?:(?:Mme|Madame|Mdme|Mlle|Mdlle|Mr|Mrs|Miss|Dr|Sir|Lady)\.?\s+)?"
        r"(?:d'|de |du |la |le )?[A-Z]",
        s,
    ):
        return True

    # Short source lines ending with a collection/type label.
    if len(s.split()) <= 14 and not re.search(r"[\"“”]", s):
        if re.match(r"^[A-Z][A-Za-z'\- ]{0,60}\b(?:Tradition|Saga)\.$", s):
            return True
        if re.match(r"^[A-Z][A-Za-z'\- ]{0,60}Tales?\s+from\s+.+\.?$", s):
            return True
        if re.match(r"^Story\s+from\s+.+\.?$", s):
            return True
        if re.match(r"^The\s+[A-Z][A-Za-z'\- ]{0,60}\s+(?:Tales?|Saga)\.$", s):
            return True
    return False


def strip_noise(text, extra_patterns=None, protected_titles=None):
    """Drop illustration/footnote/separator/attribution paragraphs."""
    extra = [re.compile(p) for p in (extra_patterns or [])]
    protected = protected_titles or set()
    paragraphs = text.split("\n\n")
    kept = []
    removed = 0
    for paragraph in paragraphs:
        s = paragraph.strip()
        if not s:
            continue
        if protected and _title_key(s) in protected:
            kept.append(s)
            continue
        if (
            ILLUSTRATION_RE.match(s)
            or FOOTNOTE_PARA_RE.match(s)
            or BRACKET_PARA_RE.match(s)
            or PAREN_ATTRIBUTION_RE.match(s)
            or ATTRIBUTION_RE.match(s)
            or SOURCE_LINE_RE.match(s)
            or is_credit_line(s)
        ):
            removed += 1
            continue
        if STAR_SEPARATOR_RE.match(s) or OTHER_SEPARATOR_RE.match(s):
            removed += 1
            continue
        if len(s) <= 6 and PAGE_NUMBER_RE.match(s):
            removed += 1
            continue
        if re.match(
            r"^\[(?:Footnote|Illustration|Transcriber|Picture|Plate|Image)",
            s,
            re.IGNORECASE,
        ):
            removed += 1
            continue
        if any(p.match(s) for p in extra):
            removed += 1
            continue
        kept.append(s)
    return "\n\n".join(kept), removed


def strip_inline_attributions(text):
    out = []
    for paragraph in text.split("\n\n"):
        m = INLINE_ATTRIBUTION_RE.match(paragraph.strip())
        if m:
            paragraph = m.group("title").strip()
        out.append(paragraph)
    return "\n\n".join(out)


def normalize_typography(text):
    text = text.translate(CHAR_MAP).translate(SPECIAL_LATIN)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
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


# ---------------------------------------------------------------------------
# TOC extraction / matching
# ---------------------------------------------------------------------------


def normalize_title(text):
    return "".join(ch.lower() for ch in text if ch.isalnum())


def normalize_title_no_parens(text):
    text = re.sub(r"\([^)]*\)", " ", text)
    return normalize_title(text)


def parse_toc(marker_body, toc_cfg):
    lines = marker_body.splitlines()
    start_re = re.compile(toc_cfg["start"], re.MULTILINE)
    stop_re = re.compile(toc_cfg["stop"], re.MULTILINE) if toc_cfg.get("stop") else None
    start_idx = None
    for i, line in enumerate(lines):
        if start_re.match(line.strip()):
            start_idx = i
            break
    if start_idx is None:
        raise ValueError(f"TOC start not found: {toc_cfg['start']!r}")

    mode = toc_cfg["mode"]
    skip = {s.lower() for s in toc_cfg.get("skip", [])}
    entries = []
    if mode == "plain":
        for line in lines[start_idx + 1 :]:
            stripped = line.strip()
            if not stripped:
                continue
            if stop_re and stop_re.match(stripped):
                break
            if STAR_SEPARATOR_RE.match(stripped):
                break
            if stripped.lower() in skip:
                continue
            entries.append(stripped)
    elif mode == "raw_lines":
        for line in lines[start_idx + 1 :]:
            stripped = line.strip()
            if stop_re and stop_re.match(stripped):
                break
            if not stripped:
                continue
            if stripped.lower() in skip:
                continue
            entries.append(stripped)
    elif mode == "numbered":
        num_re = re.compile(r"^\s*\d+\.\s+(.+?)\s+\d+\s*$")
        for line in lines[start_idx + 1 :]:
            stripped = line.strip()
            if stop_re and stop_re.match(stripped):
                break
            if not stripped:
                continue
            m = num_re.match(line)
            if m:
                title = m.group(1).strip()
                if title.lower() not in skip:
                    entries.append(title)
    elif mode == "indented":
        for line in lines[start_idx + 1 :]:
            stripped = line.strip()
            if stop_re and stop_re.match(stripped):
                break
            if not stripped:
                continue
            if stripped.upper() in {"PAGE", "CONTENTS.", "CONTENTS"}:
                continue
            if line[:1].isspace():
                title = re.sub(r"\s*(?:--)?\s*PAGE\s*$", "", stripped).strip()
                title = re.sub(r"\s+\d+\s*$", "", title).strip()
                title = re.sub(r"\s*--\s*$", "", title).strip()
                if title and title.lower() not in skip:
                    entries.append(title)
            else:
                # Section heading, e.g. "THE TROOPING FAIRIES--".
                if (
                    len(stripped) <= 90
                    and re.search(r"[A-Za-z]", stripped)
                    and stripped == stripped.upper()
                ):
                    title = re.sub(r"\s*(?:--)?\s*PAGE\s*$", "", stripped).strip()
                    title = re.sub(r"\s+\d+\s*$", "", title).strip()
                    title = re.sub(r"\s*--\s*$", "", title).strip()
                    if title and title.lower() not in skip:
                        entries.append(title)
    else:
        raise ValueError(f"Unknown TOC mode: {mode}")
    return entries


def filter_dropped_toc_titles(titles, meta):
    """Exclude TOC entries that name dropped editorial section headings."""
    drop_res = [
        re.compile(spec["start"], re.IGNORECASE)
        for spec in meta.get("drop_sections", [])
    ]
    if not drop_res:
        return list(titles)
    filtered = []
    for title in titles:
        s = title.strip()
        if any(rx.match(s) or rx.match(s + ".") for rx in drop_res):
            continue
        filtered.append(title)
    return filtered


def _build_toc_candidates(content):
    """Index paragraphs and short consecutive paragraph runs for TOC matching.

    Some Gutenberg headings are split over 2-3 paragraphs (e.g. "THE" /
    "SLEEPING BEAUTY IN THE WOOD." or "CINDERELLA" / "OR," / "The Little
    Glass Slipper.").  Indexing short runs lets TOC titles still match.
    """
    paras = content.split("\n\n")
    starts = []
    pos = 0
    for p in paras:
        starts.append(pos)
        pos += len(p) + 2
    candidates = []
    lookup = {}
    for i in range(len(paras)):
        parts = []
        total_len = 0
        for j in range(i, min(i + 3, len(paras))):
            p = paras[j].strip()
            if not p:
                break
            parts.append(p)
            total_len += len(p) + 1
            if total_len > 240:
                break
            combined = " ".join(parts)
            key = normalize_title(combined)
            if not key:
                continue
            key_np = normalize_title_no_parens(combined)
            idx = len(candidates)
            candidates.append(
                (starts[i], tuple(range(i, j + 1)), key, key_np, combined)
            )
            lookup.setdefault(key, []).append(idx)
            if key_np != key:
                lookup.setdefault(key_np, []).append(idx)
    return candidates, lookup


def _candidate_is_heading(cand):
    """Check that a fuzzy TOC candidate paragraph looks like a heading."""
    text = cand[4].strip()
    if not text or len(text) > 140 or len(text.split()) > 18:
        return False
    if text.startswith(('"', "'", "“", "‘", "(", "[")):
        return False
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(c.isupper() for c in letters) / len(letters) >= 0.75


def segment_by_toc(content, toc_titles, *, fuzzy=False, min_chars=MIN_SEGMENT_CHARS):
    candidates, lookup = _build_toc_candidates(content)
    used = set()
    marks = []
    missing = []

    def usable(cand):
        return all(ix not in used for ix in cand[1])

    def find_title(title):
        key = normalize_title(title)
        key_np = normalize_title_no_parens(title)
        for k in (key, key_np):
            if not k:
                continue
            for ci in lookup.get(k, []):
                cand = candidates[ci]
                if usable(cand):
                    return cand
        if not fuzzy:
            return None
        best = None
        keys = [k for k in (key, key_np) if k]
        for cand in candidates:
            if not usable(cand):
                continue
            for a in keys:
                if len(a) < 8:
                    continue
                for b in (cand[2], cand[3]):
                    if len(b) < 8:
                        continue
                    if a.startswith(b) or b.startswith(a):
                        # TOC titles are frequently abbreviated in the body,
                        # e.g. "The Story of Conn-eda" vs "...; or, The Golden
                        # Apples of Lough Erne".  Only accept prefix matches
                        # against a heading-like paragraph, never prose.
                        if not _candidate_is_heading(cand):
                            continue
                        score = 1.0
                    else:
                        if abs(len(a) - len(b)) > max(15, len(a) // 3):
                            continue
                        score = SequenceMatcher(None, a, b).ratio()
                    if score >= 0.85 and (best is None or score > best[0]):
                        best = (score, cand)
        return best[1] if best else None

    for title in toc_titles:
        cand = find_title(title)
        if cand is None:
            missing.append(title)
            continue
        used.update(cand[1])
        marks.append((cand[0], title))

    if missing:
        print(f"    [warn] TOC titles not matched in body: {missing}")

    if not marks:
        return [{"title": "Story", "start": 0, "end": len(content)}]

    marks.sort(key=lambda item: item[0])
    deduped = []
    for pos, title in marks:
        if not deduped or pos > deduped[-1][0]:
            deduped.append((pos, title))
    marks = deduped

    segments = []
    if marks[0][0] > 0:
        prefix = content[: marks[0][0]]
        if prefix.strip():
            segments.append({"title": "Opening", "start": 0, "end": marks[0][0]})
    for j, (pos, title) in enumerate(marks):
        end = marks[j + 1][0] if j + 1 < len(marks) else len(content)
        segments.append({"title": title, "start": pos, "end": end})
    return merge_small_segments(segments, min_chars=min_chars)


# ---------------------------------------------------------------------------
# Heading segmentation
# ---------------------------------------------------------------------------


def _heading_base_checks(s, *, max_len, exclude_re):
    if not (2 <= len(s) <= max_len):
        return False
    if not re.search(r"[A-Za-z]", s):
        return False
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 2:
        return False
    if exclude_re and re.search(exclude_re, s):
        return False
    if re.fullmatch(r"[IVXLCDM.\s]+", s):
        return False
    if s.upper() in EXCLUDED_HEADINGS:
        return False
    return True


def is_allcaps_heading(
    s,
    *,
    max_len=100,
    max_words=22,
    allow_period=False,
    exclude_re=None,
):
    if not _heading_base_checks(s, max_len=max_len, exclude_re=exclude_re):
        return False
    if s.startswith(('"', "'", "(", "[", "{", "-", "—", "“", "”")):
        return False
    if '"' in s or "“" in s or "”" in s:
        return False
    if s.endswith((",", ";", ":", "-", "—")):
        return False
    if s.endswith(".") and not allow_period:
        return False
    if s.endswith(".") and allow_period and s.endswith(".."):
        return False
    # Parenthetical source notes, e.g. "KING KOJATA (From the Russian)",
    # are common in the Green Fairy Book TOC/body headings.
    core = re.sub(r"\s*\([^()]*\)\s*$", "", s).strip()
    letters = [c for c in core if c.isalpha()]
    if not letters:
        return False
    if sum(c.isupper() for c in letters) / len(letters) < 0.85:
        return False
    if not re.search(r"[A-Z]", core):
        return False
    if len(s.split()) > max_words:
        return False
    # Internal chapter/part markers are not story titles.
    if re.match(
        r"^(?:CHAPTER|CHAP\.|PART|BOOK|SECTION|VOLUME)\s+(?:[IVXLC]+|\d+|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ELEVEN|TWELVE)\b",
        s,
    ):
        return False
    if re.match(r"^(?:FIRST|SECOND|THIRD|FOURTH)\s+STORY\b", s):
        return False
    return True


def is_titlecase_heading(
    s,
    *,
    min_ratio=0.45,
    max_words=12,
    exclude_re=None,
    max_len=100,
    allow_period=False,
):
    if not _heading_base_checks(s, max_len=max_len, exclude_re=exclude_re):
        return False
    if s.startswith(('"', "'", "_", "[", "(", "{", "—", "-", "“", "”")):
        return False
    if '"' in s or "“" in s or "”" in s or "--" in s:
        return False
    if s.endswith((":", ";", ",")):
        return False
    if s.endswith("."):
        if not allow_period or s.endswith("..") or len(re.findall(r"\.", s)) > 1:
            return False
    if s.endswith(("?", "!")) and len(s.split()) > 1 and not allow_period:
        return False
    if re.match(
        r"^(?:From|By|Translated|Adapted|Retold|Illustrated|Source|Taken|After|Based|Chapter|Part|Section|Book|Volume|Contents|Preface|Introduction|Notes?|Glossary|Appendix|Opening|The End)\b",
        s,
    ):
        return False
    if re.match(r"^(?:CHAPTER|CHAP\.|PART)\s+(?:[IVXLC]+|\d+)\b", s):
        return False
    if not s[0].isupper():
        return False
    if s.isupper():
        return False
    words = s.split()
    if len(words) > max_words:
        return False
    upper_words = sum(1 for w in words if w[0].isupper())
    if upper_words / len(words) < min_ratio:
        return False
    return True


def combine_adjacent_marks(marks, content):
    """Merge headings that are immediately consecutive paragraphs."""
    if not marks:
        return marks
    paras = content.split("\n\n")
    starts = []
    pos = 0
    for p in paras:
        starts.append(pos)
        pos += len(p) + 2
    pos_to_idx = {pos: i for i, pos in enumerate(starts)}

    combined = []
    i = 0
    while i < len(marks):
        pos, title = marks[i]
        idx = pos_to_idx.get(pos)
        if idx is None:
            combined.append((pos, title))
            i += 1
            continue
        parts = [title]
        end_idx = idx
        j = i + 1
        while (
            j < len(marks)
            and marks[j][0] in pos_to_idx
            and pos_to_idx[marks[j][0]] == end_idx + 1
        ):
            end_idx = pos_to_idx[marks[j][0]]
            parts.append(marks[j][1])
            j += 1
        combined.append((pos, " ".join(parts)))
        i = j
    return combined


def merge_small_segments(segments, *, min_chars=MIN_SEGMENT_CHARS):
    """Merge tiny segments (usually false-positive headings) into neighbors."""
    if len(segments) <= 1:
        return segments
    merged = []
    for seg in segments:
        if merged and (seg["end"] - seg["start"]) < min_chars:
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(dict(seg))
    # A tiny opening prefix belongs to the following story; keep its title.
    if len(merged) > 1 and (merged[0]["end"] - merged[0]["start"]) < min_chars:
        merged[1]["start"] = merged[0]["start"]
        merged.pop(0)
    return merged


def segment(content, meta):
    mode = meta["segment"]
    min_chars = meta.get("min_chars", MIN_SEGMENT_CHARS)
    combine = meta.get("combine", False)
    exclude_re = meta.get("exclude_re") or (
        r"^(?:FIRST|SECOND|THIRD|FOURTH)\s+STORY\b"
        if mode in ("allcaps", "titlecase")
        else None
    )

    if mode in ("allcaps", "titlecase"):
        marks = []
        paragraphs = _paragraphs_with_offsets(content)
        if mode == "allcaps":
            allow_period = meta.get("allow_period", False)
            max_len = meta.get("max_len", 100)
            max_words = meta.get("max_words", 22)
            require_prev_punct = meta.get("require_prev_punct", False)
            for idx, (pos, p) in enumerate(paragraphs):
                s = p.strip()
                if require_prev_punct and idx > 0:
                    prev = paragraphs[idx - 1][1].strip()
                    if prev and not prev.rstrip(" \t\n\"'”’»)]}").endswith(
                        (".", "!", "?", ":", ";")
                    ):
                        continue
                if is_allcaps_heading(
                    s,
                    allow_period=allow_period,
                    max_len=max_len,
                    max_words=max_words,
                    exclude_re=exclude_re,
                ):
                    marks.append((pos, s))
            if combine:
                # Include title fragments ending in ";" or "," that are
                # continued by an adjacent heading, e.g.
                # "FORTUNE'S FAVOURITE;" / "OR, THE WONDERFUL ADVENTURES...".
                heading_positions = {pos for pos, _ in marks}
                for idx, (pos, p) in enumerate(paragraphs):
                    s = p.strip()
                    if pos in heading_positions:
                        continue
                    if not s or s[-1] not in ";,":
                        continue
                    core = s[:-1].strip()
                    if not is_allcaps_heading(
                        core,
                        allow_period=allow_period,
                        max_len=max_len,
                        max_words=max_words,
                        exclude_re=exclude_re,
                    ):
                        continue
                    if idx + 1 < len(paragraphs):
                        next_pos = paragraphs[idx + 1][0]
                        if next_pos in heading_positions:
                            marks.append((pos, s))
        else:
            for pos, p in paragraphs:
                s = p.strip()
                if is_titlecase_heading(
                    s,
                    allow_period=meta.get("allow_period", False),
                    min_ratio=meta.get("min_ratio", 0.45),
                    max_words=meta.get("max_words", 12),
                    max_len=meta.get("max_len", 100),
                    exclude_re=exclude_re,
                ):
                    marks.append((pos, s))
    elif mode == "regex":
        rx = re.compile(meta["heading_re"])
        title_group = meta.get("title_group", 0)
        marks = []
        for pos, p in _paragraphs_with_offsets(content):
            s = p.strip()
            if not rx.match(s):
                continue
            if exclude_re and re.search(exclude_re, s):
                continue
            m = rx.match(s)
            title = m.group(title_group) if title_group and m.lastindex else s
            marks.append((pos, title))
    elif mode == "toc":
        toc_titles = meta.get("toc_titles")
        if toc_titles is None:
            toc_titles = parse_toc(meta["_marker_body"], meta["toc"])
        toc_titles = filter_dropped_toc_titles(toc_titles, meta)
        return segment_by_toc(
            content,
            toc_titles,
            fuzzy=meta.get("toc_fuzzy", False),
            min_chars=min_chars,
        )
    else:
        raise ValueError(f"Unknown segment mode: {mode}")

    # Explicit extra headings (e.g. quoted or otherwise unusual titles).
    extra_marks = []
    for pattern in meta.get("extra_heading_re") or []:
        rx_extra = re.compile(pattern)
        for pos, p in _paragraphs_with_offsets(content):
            s = p.strip()
            if rx_extra.match(s):
                extra_marks.append((pos, s))
    if extra_marks:
        marks = list(marks) + extra_marks

    # Deduplicate and sort.
    deduped = []
    for pos, title in sorted(marks, key=lambda x: x[0]):
        if not deduped or pos > deduped[-1][0]:
            deduped.append((pos, title))
    marks = deduped
    if combine:
        marks = combine_adjacent_marks(marks, content)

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
    return merge_small_segments(segments, min_chars=min_chars)


def _paragraphs_with_offsets(content):
    out = []
    pos = 0
    for p in content.split("\n\n"):
        out.append((pos, p))
        pos += len(p) + 2
    return out


def _prev_nonempty_line(lines, i):
    j = i - 1
    while j >= 0:
        if lines[j].strip():
            return lines[j].strip()
        j -= 1
    return ""


def clean_book(meta):
    path = RAW_DIR / meta["file"]
    if not path.exists():
        raise FileNotFoundError(f"Missing raw book: {path}")
    raw_text = read_book(path)
    marker_body = cut_gutenberg_markers(raw_text)

    content = marker_body
    if meta.get("strip_indented_blocks"):
        content = strip_indented_blocks(content)
    if meta.get("start"):
        content = cut_front_matter(
            content, meta["start"], meta.get("start_occ", "first")
        )
    if meta.get("end"):
        content = cut_back_matter(content, meta["end"], meta.get("end_occ", "first"))

    content = reflow(content)
    content = normalize_typography(content)
    if meta.get("drop_sections"):
        content = strip_dropped_sections(content, meta["drop_sections"])

    protected = set()
    if meta.get("segment") == "toc":
        toc_titles = meta.get("toc_titles")
        if toc_titles is None:
            try:
                toc_titles = parse_toc(marker_body, meta["toc"])
            except Exception:
                toc_titles = []
        toc_titles = filter_dropped_toc_titles(toc_titles, meta)
        protected = {_title_key(t) for t in toc_titles if t}
    for title in meta.get("protected_extra_titles", []):
        protected.add(_title_key(title))

    content, n_noise = strip_noise(
        content,
        extra_patterns=meta.get("extra_noise_re"),
        protected_titles=protected,
    )
    if meta.get("strip_inline_attributions", True):
        content = strip_inline_attributions(content)
    content = PAREN_MARK_RE.sub("", content)
    content = collapse_whitespace(content)
    if not content:
        raise ValueError(f"Cleaned content is empty for {meta['file']}")
    return content, marker_body, n_noise


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    combined = ""
    manifest_books = []
    total_words = 0
    total_noise = 0
    total_stories = 0

    print("Preparing dataset:")
    for meta in BOOKS:
        content, marker_body, n_noise = clean_book(meta)
        seg_meta = dict(meta)
        seg_meta["_marker_body"] = marker_body
        segments = segment(content, seg_meta)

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
            f"  [OK] {meta['title']:<42} {len(content):>9,} chars | "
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
                raise AssertionError(
                    f"Bad offsets for {book['title']} / {story['title']}"
                )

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
