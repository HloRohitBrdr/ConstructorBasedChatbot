import os, json, tempfile
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from nlp_utils import parse_text_to_rows
from stt_eleven import transcribe_elevenlabs
from validator_azure import azure_validate_rows
from persistence import persist_rows

# 🔧 NEW: post-correction for ElevenLabs STT (snaps tokens to your vocab)
from spelling_fix import normalize_hinglish_transcript

# Optional: WebM/M4A → WAV (needs ffmpeg installed)
from pydub import AudioSegment


# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------
load_dotenv()

app = FastAPI(title="Construction Bot (Local)")

# CORS so the browser mic page can POST audio to the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (index.html = mic page with review)
app.mount("/static", StaticFiles(directory="static"), name="static")


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _convert_to_wav(audio_bytes: bytes, src_mime: str) -> bytes:
    """
    Convert webm/m4a/mp3/etc. to 16k mono WAV using ffmpeg (via pydub).
    If format is already wav, returns original bytes.
    """
    if src_mime and src_mime.startswith("audio/wav"):
        return audio_bytes

    with tempfile.NamedTemporaryFile(suffix=".in", delete=False) as fin:
        fin.write(audio_bytes)
        in_path = fin.name

    out_path = in_path + ".wav"
    try:
        AudioSegment.from_file(in_path)\
            .set_frame_rate(16000)\
            .set_channels(1)\
            .export(out_path, format="wav")
        with open(out_path, "rb") as f:
            return f.read()
    finally:
        try: os.remove(in_path)
        except: pass
        try: os.remove(out_path)
        except: pass


def _preserve_numeric_fields(orig_rows: List[Dict[str, Any]],
                             new_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sticky-merge: keep quantity/unit/material from the parser when validator
    returns them empty/None; also enforce same row count.
    """
    out: List[Dict[str, Any]] = []

    # Enforce same length by padding/trimming
    n = max(len(orig_rows), len(new_rows))
    padded_new = list(new_rows) + [{} for _ in range(n - len(new_rows))]
    padded_orig = list(orig_rows) + [{} for _ in range(n - len(orig_rows))]

    for i in range(n):
        o = dict(padded_orig[i] or {})
        v = dict(padded_new[i] or {})

        # copy through all existing validator fields first
        merged = {**o, **v}

        # preserve essentials if validator dropped them
        if merged.get("quantity") in (None, "", "null"):
            merged["quantity"] = o.get("quantity")
        if not merged.get("unit"):
            merged["unit"] = o.get("unit")
        if not merged.get("material"):
            merged["material"] = o.get("material")
        if merged.get("confidence") is None and o.get("confidence") is not None:
            merged["confidence"] = o["confidence"]

        # Always keep original source_text/date/site if validator omits them
        for k in ("source_text", "date", "site"):
            if not merged.get(k) and o.get(k):
                merged[k] = o[k]

        out.append(merged)

    # Trim to original count (we never want more rows than parsed)
    return out[:len(orig_rows)]


def _maybe_validate(rows: List[Dict[str, Any]], source_text: str,
                    enabled: bool) -> List[Dict[str, Any]]:
    """Run Azure validator (optional) and apply sticky merge."""
    if not enabled:
        return rows
    orig = [dict(r) for r in rows]
    try:
        validated = azure_validate_rows(orig, source_text=source_text)
        return _preserve_numeric_fields(orig, validated)
    except Exception as e:
        print("Azure validate error:", e)
        # On any error, fall back to original parse
        return orig


def _to_latin(txt: str) -> str:
    """Best-effort transliteration to Latin for UI display."""
    try:
        from unidecode import unidecode
        return unidecode(txt or "")
    except Exception:
        return txt or ""


def _rows_with_latin_source(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return a copy of rows with source_text transliterated to Latin for UI."""
    out = []
    for r in rows:
        rr = dict(r)
        rr["source_text"] = _to_latin(rr.get("source_text", ""))
        out.append(rr)
    return out


# -----------------------------------------------------------------------------
# Routes: UI / health
# -----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    """Serve mic UI with preview table (static/index.html)."""
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.get("/health")
def health():
    return {"ok": True}


# -----------------------------------------------------------------------------
# Routes: Text mode (quick test)
# -----------------------------------------------------------------------------
@app.post("/ingest")
def ingest_text(
    text: str = Form(...),
    site: str = Form("Site-1"),
    date: str = Form(None),
    validate_with_llm: bool = Form(True),
):
    """
    Quick text input → parse → (optional) validate → persist immediately.
    """
    parsed = parse_text_to_rows(text, site=site, date=date)
    rows = parsed["rows"]

    rows = _maybe_validate(rows, source_text=text, enabled=validate_with_llm)

    msg = persist_rows(rows)
    # For API response, show Latin source_text
    return {
        "ok": True,
        "rows": _rows_with_latin_source(rows),
        "message": msg
    }


# -----------------------------------------------------------------------------
# Routes: Voice (auto-save mode)
# -----------------------------------------------------------------------------
@app.post("/voice-ingest")
async def voice_ingest(
    file: UploadFile = File(...),
    site: str = Form("Site-1"),
    date: str = Form(None),
    validate_with_llm: bool = Form(True),
):
    """
    Voice file → STT → post-correct → parse → (optional) validate → persist.
    """
    audio_bytes = await file.read()
    mime = file.content_type or "audio/mpeg"

    # Convert browser recordings (webm/opus, m4a, ogg, etc.) → wav
    if mime in ("audio/webm", "audio/webm;codecs=opus", "audio/m4a", "audio/ogg", "video/webm"):
        try:
            audio_bytes = _convert_to_wav(audio_bytes, mime)
            mime = "audio/wav"
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Audio convert failed: {e}")

    # STT (ElevenLabs)
    try:
        transcript = transcribe_elevenlabs(audio_bytes, mime)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"STT failed: {e}")

    # 🔧 Post-correct Hinglish noise → snap to vocab (khlw→kilo, symntt→cement, ptty→putty)
    cleaned_transcript = normalize_hinglish_transcript(transcript)

    # Parse
    parsed = parse_text_to_rows(cleaned_transcript, site=site, date=date)
    rows = parsed["rows"]

    # Optional Azure fix (sticky)
    rows = _maybe_validate(rows, source_text=cleaned_transcript, enabled=validate_with_llm)

    # Persist
    msg = persist_rows(rows)

    # Respond with Latin transcript & source_text for UI
    return {
        "ok": True,
        "transcript": _to_latin(cleaned_transcript),
        "rows": _rows_with_latin_source(rows),
        "message": msg
    }


# -----------------------------------------------------------------------------
# Routes: Voice (preview + review table; NO SAVE)
# -----------------------------------------------------------------------------
@app.post("/voice-preview")
async def voice_preview(
    file: UploadFile = File(...),
    site: str = Form("Site-1"),
    date: str = Form(None),
    validate_with_llm: bool = Form(True),
):
    """
    Voice file → STT → post-correct → parse → (optional) validate → return only.
    Frontend shows editable table; user reviews before saving.
    """
    audio_bytes = await file.read()
    mime = file.content_type or "audio/mpeg"

    # Convert if needed
    if mime in ("audio/webm", "audio/webm;codecs=opus", "audio/m4a", "audio/ogg", "video/webm"):
        try:
            audio_bytes = _convert_to_wav(audio_bytes, mime)
            mime = "audio/wav"
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Audio convert failed: {e}")

    # STT (ElevenLabs)
    try:
        transcript = transcribe_elevenlabs(audio_bytes, mime)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"STT failed: {e}")

    # 🔧 Post-correct Hinglish noise
    cleaned_transcript = normalize_hinglish_transcript(transcript)

    # Parse
    parsed = parse_text_to_rows(cleaned_transcript, site=site, date=date)
    rows = parsed["rows"]

    # Optional Azure fix (sticky)
    rows = _maybe_validate(rows, source_text=cleaned_transcript, enabled=validate_with_llm)

    # Return preview only (Latin for UI)
    resp: Dict[str, Any] = {
        "ok": True,
        "mode": "preview",
        "transcript": _to_latin(cleaned_transcript),
        "rows": _rows_with_latin_source(rows),
    }
    if "normalized_text" in parsed:
        resp["normalized_text"] = parsed["normalized_text"]
    if "debug_chunks" in parsed:
        resp["debug_chunks"] = parsed["debug_chunks"]

    return resp


# -----------------------------------------------------------------------------
# Routes: Save reviewed rows to DB/CSV
# -----------------------------------------------------------------------------
class RowIn(BaseModel):
    date: str
    site: str
    material: str
    quantity: Optional[float] = None
    unit: str
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    source_text: Optional[str] = None

class SaveRowsIn(BaseModel):
    rows: List[RowIn]

@app.post("/save-rows")
def save_rows(payload: SaveRowsIn):
    """
    Accepts reviewed rows from the frontend table and persists them.
    """
    clean: List[Dict[str, Any]] = []
    for r in payload.rows:
        d = r.dict()
        # Drop obviously incomplete rows
        if not d.get("material") or not d.get("unit"):
            continue
        clean.append(d)

    if not clean:
        raise HTTPException(status_code=400, detail="No valid rows to save.")

    msg = persist_rows(clean)
    return {"ok": True, "saved": len(clean), "message": msg}


# -----------------------------------------------------------------------------
# Optional: quick CSV export (if SAVE_MODE=csv)
# -----------------------------------------------------------------------------
@app.get("/export")
def export_csv():
    """
    If you are saving to CSV, this lets you download it quickly.
    """
    path = os.environ.get("CSV_PATH", "./material_logs.csv")
    if not os.path.exists(path):
        return {"ok": False, "message": "CSV not found"}
    return FileResponse(path, media_type="text/csv", filename="material_logs.csv")
