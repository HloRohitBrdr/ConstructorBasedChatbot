# spelling_fix.py
# Light post-correction for ElevenLabs STT (Hinglish/Urdu/Hindi → clean Latin).
# It snaps noisy tokens to your known vocabulary (materials + units + numbers).

from typing import List, Set
from rapidfuzz import process, fuzz
from unidecode import unidecode

# Pull vocab from your configs/parsers
from materials_config import MATERIALS, UNITS
from nlp_utils import NUM_WORDS  # uses the map you already have

# --- Build a vocabulary of allowed tokens
_MATERIAL_TOKENS: Set[str] = set()
for aliases in MATERIALS.values():
    for a in aliases:
        _MATERIAL_TOKENS.add(a.lower())

_UNIT_TOKENS: Set[str] = set()
for aliases in UNITS.values():
    for a in aliases:
        _UNIT_TOKENS.add(a.lower())

_NUM_WORD_TOKENS: Set[str] = set(NUM_WORDS.keys())

_STOPWORDS: Set[str] = {
    "aaj","aj","ke","din","aur","and","or","plus","with","along","today",
    "of","the","to","for","mein","me","per","each"
}

# Extra “canonical” words that help
_EXTRA: Set[str] = {
    "cement","putty","sand","aggregate","plastic","sheet","bricks","brick",
    "tmt","bar","wire","binding","tractor","trolley","bag","bags","kg","kilo",
    "cum","m3","piece","pieces","pcs","liter","ltr","pipe","pipes"
}

_VOCAB: List[str] = sorted(_MATERIAL_TOKENS | _UNIT_TOKENS | _NUM_WORD_TOKENS | _EXTRA | _STOPWORDS)

def _clean_token(tok: str) -> str:
    t = unidecode(tok).lower().strip()
    # keep numbers as-is
    if t.replace(".", "", 1).isdigit():
        return t
    if len(t) <= 1:
        return t

    # already in whitelist
    if t in _VOCAB:
        return t

    # try fuzzy snap
    cand = process.extractOne(
        t,
        _VOCAB,
        scorer=fuzz.WRatio  # robust mixed scorer
    )
    if cand:
        word, score, _ = cand
        # threshold: 85 is safe; adjust to 80 if still missing
        if score >= 85:
            return word

    # some super-common fixes (before returning)
    _manual = {
        "khlw": "kilo",
        "kilo": "kilo",
        "symnt": "cement",
        "symntt": "cement",
        "ptty": "putty",
        "plsttkh": "plastic",
        "ttrykhtr": "tractor",
        "ttrykhtrr": "tractor",
        "ryt": "reta",  # Hinglish “ret” → sand
        "ret": "reta",
        "rhet": "reta",
        "borya": "boriya",
        "boriya": "boriya",
    }
    if t in _manual:
        return _manual[t]

    return t

def normalize_hinglish_transcript(text: str) -> str:
    """
    1) Unidecode to Latin
    2) Tokenize on whitespace
    3) Fuzzy-correct each token to vocab
    """
    if not text:
        return text
    t = unidecode(text)
    toks = t.split()
    fixed = [_clean_token(tok) for tok in toks]
    # collapse double spaces etc.
    return " ".join(fixed)
