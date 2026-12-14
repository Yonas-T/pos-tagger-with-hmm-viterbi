"""Shared Amharic normaliser and tokeniser.

Rules
-----
1. Unicode NFC.
2. Quote variants (“ ” « » „ \\x93 \\x94) -> '"',  (‘ ’) -> "'"; other C1 control
   characters (U+0080-U+009F, mis-decoded cp1252 bytes) are removed.
3. Two Ethiopic word separators '፡፡' or ASCII '::' -> '።' (common substitute for the full stop).
4. Single Ethiopic word separator '፡' -> space (it is a word boundary, not a token).
5. Optional homophone normalisation (see HOMOPHONE_MAP).
6. Split on whitespace, then detach the punctuation characters in SPLIT_PUNCT from words.
   '-', '/', '.', ':' stay inside tokens because they occur in dates (1/1994), decimals
   (8.5621) and hyphenated compounds (ስነ-ዜጋ); on their own they remain separate tokens.
"""
import re
import unicodedata

SENT_END = {"።", "!", "?", "፧"}
# Characters always split off as separate punctuation tokens
SPLIT_PUNCT = "።፣፤፥፦፧፨!?\"'«»“”‘’()[]{}"

_QUOTES = {"“": '"', "”": '"', "«": '"', "»": '"', "„": '"',
           "\x93": '"', "\x94": '"', "‘": "'", "’": "'"}


def _series(src_start: int, dst_start: int, n: int = 8) -> dict:
    return {chr(src_start + i): chr(dst_start + i) for i in range(n)}


# Letters that are pronounced identically in modern Amharic and spelled inconsistently.
HOMOPHONE_MAP = {}
HOMOPHONE_MAP.update(_series(0x1210, 0x1200))  # ሐ ሑ ሒ ሓ ሔ ሕ ሖ ሗ -> ሀ series
HOMOPHONE_MAP.update(_series(0x1280, 0x1200))  # ኀ series -> ሀ series
HOMOPHONE_MAP.update(_series(0x1220, 0x1230))  # ሠ series -> ሰ series
HOMOPHONE_MAP.update(_series(0x12D0, 0x12A0))  # ዐ series -> አ series
HOMOPHONE_MAP.update(_series(0x1340, 0x1338))  # ፀ series -> ጸ series
# 4th-order 'a' forms that are written interchangeably with the 1st order
HOMOPHONE_MAP.update({"ሃ": "ሀ", "ኣ": "አ"})
# after the series maps, ሓ/ኃ/ዓ became ሃ/ሃ/ኣ -> fold those too
_HOMO_TABLE = str.maketrans(HOMOPHONE_MAP)
_FOLD4 = str.maketrans({"ሃ": "ሀ", "ኣ": "አ"})

_QUOTE_TABLE = str.maketrans(_QUOTES)
_TOKEN_RE = re.compile("[" + re.escape(SPLIT_PUNCT) + "]|[^\\s" + re.escape(SPLIT_PUNCT) + "]+")
_WORDCHAR_RE = re.compile(r"\w")
_C1_RE = re.compile("[\x80-\x9f]")


def normalize(text: str, homophones: bool = True) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_QUOTE_TABLE)
    text = _C1_RE.sub("", text)  # stray C1 control chars (cp1252 bytes mis-decoded, e.g. \x97 inside words)
    text = text.replace("፡፡", "።").replace("::", "።")
    text = text.replace("፡", " ")
    if homophones:
        text = text.translate(_HOMO_TABLE).translate(_FOLD4)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str, homophones: bool = True) -> list:
    """Normalise and split raw text into tokens."""
    return _TOKEN_RE.findall(normalize(text, homophones))


def is_punct_token(tok: str) -> bool:
    """True if the token contains no letter or digit (pure punctuation/symbol)."""
    return _WORDCHAR_RE.search(tok) is None or tok == "_"


def split_sentences(tokens: list) -> list:
    """Split a token list into sentences after sentence-final punctuation (for raw text, e.g. GPAC)."""
    sents, cur = [], []
    for t in tokens:
        cur.append(t)
        if t in SENT_END:
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    return sents


if __name__ == "__main__":
    demo = "የኢትዮጵያ ፌዴራላዊ ዲሞክራሲያዊ ሪፐብሊክ ፣ “ሰላም” ነው፡፡ በ6.8ሚሊየን ብር 1/1994 ዓ.ም ተጠናቀቀ።"
    print(tokenize(demo))
    print(split_sentences(tokenize(demo)))
