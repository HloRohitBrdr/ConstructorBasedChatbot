# nlp_utils.py
# -----------------------------------------------------------------------------
# Text → structured rows for construction logs (India, Hinglish + Urdu)
# - Robust split on Hindi/Urdu joiners & punctuation (NOT on '.')
# - Digit normalization (Devanagari / Urdu / Arabic-Indic)
# - Number words (Hi/En/Ur) + fractional words
# - Unit shorthand normalizer (k.g. → kg, c.u.m. → cum, m . 3 → m3, etc.)
# - TF-IDF + SBERT ensemble for material
# - Site-specific conversions
# -----------------------------------------------------------------------------

import re
import datetime
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from materials_config import MATERIALS, UNITS, CONVERSIONS, best_unit_fallback

# =========================
# Digit & number-word maps
# =========================

# Devanagari → ASCII
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# Urdu/Persian digits → ASCII
URDU_DIGITS       = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
# Arabic-Indic digits → ASCII
ARABIC_INDIC      = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# Basic 1–100 & tens; Hinglish; English; Urdu; STT misspellings
NUM_WORDS = {
    # Hindi (Devanagari)
    "एक":"1","दो":"2","तीन":"3","चार":"4","पांच":"5","पाँच":"5","छह":"6","सात":"7","आठ":"8","नौ":"9","दस":"10",
    "ग्यारह":"11","बारह":"12","तेरह":"13","चौदह":"14","पंद्रह":"15","सोलह":"16","सत्रह":"17","अठारह":"18","उन्नीस":"19","बीस":"20",
    "इक्कीस":"21","बाइस":"22","तेइस":"23","चौबीस":"24","पच्चीस":"25","छब्बीस":"26","सत्ताईस":"27","अट्ठाईस":"28","उन्नतीस":"29",
    "तीस":"30","चालीस":"40","पचास":"50","साठ":"60","सत्तर":"70","अस्सी":"80","नब्बे":"90","सौ":"100",
    # Hinglish (latin)
    "ek":"1","do":"2","teen":"3","char":"4","panch":"5","chhe":"6","saat":"7","aath":"8","nau":"9","das":"10",
    "gyarah":"11","barah":"12","terah":"13","chaudah":"14","pandrah":"15","solah":"16","satrah":"17","atharah":"18",
    "unnis":"19","bees":"20","ikkyis":"21","bais":"22","teis":"23","chaubees":"24","pachees":"25","chabbis":"26",
    "sattais":"27","athais":"28","unnatis":"29","tees":"30","chalis":"40","pachaas":"50","saath":"60","sattar":"70",
    "assi":"80","nabbe":"90","sau":"100",
    # English
    "one":"1","two":"2","three":"3","four":"4","five":"5","six":"6","seven":"7","eight":"8","nine":"9","ten":"10",
    "eleven":"11","twelve":"12","thirteen":"13","fourteen":"14","fifteen":"15","sixteen":"16","seventeen":"17",
    "eighteen":"18","nineteen":"19","twenty":"20","thirty":"30","forty":"40","fifty":"50","sixty":"60","seventy":"70",
    "eighty":"80","ninety":"90","hundred":"100",
    # Urdu
    "ایک":"1","دو":"2","تین":"3","چار":"4","پانچ":"5","چھ":"6","سات":"7","آٹھ":"8","نو":"9","دس":"10",
    "گیارہ":"11","بارہ":"12","تیرہ":"13","چودہ":"14","پندرہ":"15","سولہ":"16","سترہ":"17","اٹھارہ":"18","انیس":"19","بیس":"20",
    "تیس":"30","چالیس":"40","پچاس":"50","ساٹھ":"60","ستر":"70","اسی":"80","نوے":"90","سو":"100",
    # Frequent STT variants
    "faiv":"5","fiv":"5","fayv":"5","thri":"3","sevven":"7","tventy":"20","tweenty":"20",
}

# Fractional words
FRACTIONS = {
    "आधा": 0.5, "आध": 0.5, "aadha": 0.5, "adha": 0.5, "half": 0.5,
    "डेढ़": 1.5, "dedh": 1.5,
}

# Split joiners (NO plain dot to avoid breaking k.g. etc.)
JOINERS_REGEX = (
    r"(?:\b(?:aur|और|اور|plus|or|ya|with|along|and)\b|,|，|،|&|;|।|۔|\+)"
)

# =========================
# Normalization helpers
# =========================

def _fix_unit_shorthand(t: str) -> str:
    """
    Normalize dotted/spaced unit shorthands before matching:
      k.g. / k g / k.g -> kg
      l.t.r / ltr      -> ltr
      m . 3 / m.3      -> m3
      c.u.m / c u m    -> cum
      p.v.c            -> pvc
      c.p.v.c          -> cpvc
    """
    rules = [
        (r"\bk\s*\.?\s*g\b", "kg"),
        (r"\bl\s*\.?\s*t\s*\.?\s*r\b", "ltr"),
        (r"\bm\s*\.?\s*3\b", "m3"),
        (r"\bc\s*\.?\s*u\s*\.?\s*m\b", "cum"),
        (r"\bp\s*\.?\s*v\s*\.?\s*c\b", "pvc"),
        (r"\bc\s*\.?\s*p\s*\.?\s*v\s*\.?\s*c\b", "cpvc"),
    ]
    for pat, rep in rules:
        t = re.sub(pat, rep, t)  # << add the missing 3rd argument
    return t


def replace_number_words(text: str) -> str:
    toks = text.split()
    out = []
    for t in toks:
        t_clean = re.sub(r"[^\w]", "", t)
        out.append(NUM_WORDS.get(t_clean, t))
    return " ".join(out)

def normalize_text(txt: str) -> str:
    t = txt.lower().strip()
    # normalize script digits
    t = t.translate(DEVANAGARI_DIGITS)
    t = t.translate(URDU_DIGITS)
    t = t.translate(ARABIC_INDIC)
    # collapse unit shorthands BEFORE split/match
    t = _fix_unit_shorthand(t)
    # map number words
    t = replace_number_words(t)
    # keep dot for decimals; remove other punctuation except split helpers
    t = re.sub(r"[^\w\s\.،，;,&\+|।|۔]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def split_items(txt: str) -> List[str]:
    parts = re.split(JOINERS_REGEX, txt)
    parts = [p.strip() for p in parts if p and p.strip()]
    # Safety net: if still too few parts but many numbers exist, split again
    if len(parts) <= 2 and re.search(r"\d+[^0-9]+\d+[^0-9]+\d+", txt):
        parts = [p.strip() for p in re.split(r"[،，,;]|।|۔", txt) if p.strip()]
    return parts

# =========================
# Quantity & unit parsing
# =========================

def _parse_fractional_prefix(chunk: str) -> Optional[float]:
    if re.search(r"\b(डेढ़|dedh)\b", chunk): return 1.5
    if re.search(r"\b(आधा|आध|aadha|adha|half)\b", chunk): return 0.5
    m = re.search(r"\b(सवा|sawa)\b\s+(\d+(\.\d+)?)", chunk)
    if m: return float(m.group(2)) + 0.25
    m = re.search(r"\b(साढ़े|saade|saadhay)\b\s+(\d+(\.\d+)?)", chunk)
    if m: return float(m.group(2)) + 0.5
    m = re.search(r"\b(पौने|paune)\b\s+(\d+(\.\d+)?)", chunk)
    if m: return max(0.0, float(m.group(2)) - 0.25)
    return None

def parse_qty_unit(chunk: str) -> Tuple[Optional[float], Optional[str]]:
    qty = None
    qmatch = re.search(r"(\d+(\.\d+)?)", chunk)
    if qmatch:
        qty = float(qmatch.group(1))
    else:
        frac = _parse_fractional_prefix(chunk)
        if frac is not None:
            qty = float(frac)

    unit = None
    # prefer longer aliases first
    alias_pairs = []
    for cu, aliases in UNITS.items():
        for a in aliases:
            alias_pairs.append((a, cu))
    alias_pairs.sort(key=lambda x: len(x[0]), reverse=True)

    for a, cu in alias_pairs:
        pattern = r"(?<!\w)" + re.escape(a) + r"(?!\w)"
        if re.search(pattern, chunk):
            unit = cu
            break

    return qty, unit

# =========================
# Material matching models
# =========================

_catalog_texts: List[str] = []
_catalog_labels: List[str] = []
for label, aliases in MATERIALS.items():
    for a in aliases:
        _catalog_texts.append(a)
        _catalog_labels.append(label)

_tfidf = TfidfVectorizer(analyzer="word", ngram_range=(1, 2))
_tfidf_mat = _tfidf.fit_transform(_catalog_texts)

_sbert = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
_alias_embs = _sbert.encode(_catalog_texts, normalize_embeddings=True)

def tfidf_match_material(chunk: str) -> Tuple[str, float]:
    sims = cosine_similarity(_tfidf.transform([chunk]), _tfidf_mat)[0]
    idx = int(np.argmax(sims))
    return _catalog_labels[idx], float(sims[idx])

def sbert_match_material(chunk: str) -> Tuple[str, float]:
    emb = _sbert.encode([chunk], normalize_embeddings=True)
    sims = (emb @ _alias_embs.T)[0]
    idx = int(np.argmax(sims))
    return _catalog_labels[idx], float(sims[idx])

def _ensemble_pick(chunk: str) -> Tuple[str, float]:
    l1, s1 = tfidf_match_material(chunk)
    l2, s2 = sbert_match_material(chunk)
    from math import tanh
    n1 = tanh(s1)
    n2 = tanh(s2)
    if l1 == l2:
        label, conf = l1, (n1 + n2) / 2.0
    else:
        if n1 >= n2:
            label, conf = l1, n1 * 0.75 + 0.25 * n2
        else:
            label, conf = l2, n2 * 0.75 + 0.25 * n1
    conf = max(0.0, min(1.0, float(conf)))
    return label, conf

# =========================
# Unit conversions
# =========================

def convert_units(row: Dict[str, Any]) -> Dict[str, Any]:
    key = (row["material"], row["unit"])
    if row.get("quantity") is not None and key in CONVERSIONS:
        rule = CONVERSIONS[key]
        row["quantity"] = round(float(row["quantity"]) * float(rule["factor"]), 3)
        row["unit"] = rule["target_unit"]
    return row

# =========================
# Main: text -> rows
# =========================

def parse_text_to_rows(text: str, site: str = "Site-1", date: Optional[str] = None) -> Dict[str, Any]:
    """
    Parse a free-form utterance into structured rows suitable for DB insert.
    Row schema:
      {date, site, material, quantity, unit, confidence, source_text}
    """
    date_val = date or str(datetime.date.today())
    norm = normalize_text(text)
    chunks = split_items(norm)

    rows: List[Dict[str, Any]] = []
    for raw in chunks:
        if not raw:
            continue
        # Skip single-char junk like 'g'
        if len(raw.replace(" ", "")) <= 1:
            continue

        qty, unit = parse_qty_unit(raw)
        label, conf = _ensemble_pick(raw)

        if unit is None:
            unit = best_unit_fallback(raw)

        row = {
            "date": date_val,
            "site": site,
            "material": label,
            "quantity": qty,
            "unit": unit,
            "confidence": round(float(conf), 3),
            "source_text": raw
        }
        row = convert_units(row)
        rows.append(row)

    return {"ok": True, "rows": rows, "normalized_text": norm, "debug_chunks": chunks}

# =========================
# Utilities
# =========================

def get_supported_materials() -> List[str]:
    return sorted(MATERIALS.keys())

# =========================
# Self-test
# =========================
if __name__ == "__main__":
    tests = [
        "100 k.g. cement, 1 tractor ret, 2 kg cement",
        "सौ किलो बजरी,  एक किलो रेता,  दो किलो सीमेंट,  पाँच प्लास्टिक शीट।",
        "aaj 100 kilo cement, 10 kilo putty aur 200 bori ret",
        "dedh bag cement aur aadha trolley ret",
        "آج کے دن چار کلو سیمنٹ، پانچ کلو پُٹی اور سات پلاسٹک شیٹ جاتے",
    ]
    for t in tests:
        print("INPUT:", t)
        res = parse_text_to_rows(t, site="Test-Site")
        print("CHUNKS:", res["debug_chunks"])
        for r in res["rows"]:
            print(" ->", r)
        print()
