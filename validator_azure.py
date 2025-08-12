import os
import json
import requests
from typing import List, Dict, Any

# Optional but helpful: pass allowed materials/units to the model
try:
    from materials_config import MATERIALS, UNITS
    _ALLOWED_MATERIALS = sorted(list(MATERIALS.keys()))
    _ALLOWED_UNITS = sorted(list(UNITS.keys()))
except Exception:
    _ALLOWED_MATERIALS = []
    _ALLOWED_UNITS = []


def _sanitize_row(edited: Dict[str, Any], original: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce types, keep essentials from original if validator dropped them."""
    out = dict(original)  # start with original and overlay edited (safer)
    if isinstance(edited, dict):
        out.update(edited)

    # quantity -> float or None
    q = out.get("quantity", None)
    try:
        if q is None or q == "" or str(q).lower() == "null":
            q = original.get("quantity")
        else:
            q = float(q)
    except Exception:
        q = original.get("quantity")
    out["quantity"] = q

    # unit/material: never empty
    if not out.get("unit"):
        out["unit"] = original.get("unit")
    if not out.get("material"):
        out["material"] = original.get("material")

    # confidence -> float 0..1 if present
    c = out.get("confidence", None)
    try:
        if c is None or c == "" or str(c).lower() == "null":
            c = original.get("confidence")
        else:
            c = float(c)
            if c < 0: c = 0.0
            if c > 1: c = 1.0
    except Exception:
        c = original.get("confidence")
    out["confidence"] = c

    # keep these if the model dropped them
    for k in ("date", "site", "source_text"):
        if not out.get(k) and original.get(k):
            out[k] = original[k]

    return out


def azure_validate_rows(rows: List[Dict[str, Any]], source_text: str) -> List[Dict[str, Any]]:
    """
    Optional: nudge/fix rows with Azure OpenAI, but NEVER lose numbers/units
    or change the number/order of rows. Returns sanitized rows.
    """
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")

    # If no config or nothing to fix, return original
    if not endpoint or not api_key or not rows:
        return rows

    low_conf = [r for r in rows if (r.get("confidence") or 0) < 0.6 or not r.get("unit") or r.get("quantity") is None]
    if not low_conf:
        return rows

    # Build concise hints
    materials_hint = ", ".join(_ALLOWED_MATERIALS[:80])  # avoid huge prompts
    units_hint = ", ".join(_ALLOWED_UNITS[:80])

    system = (
        "You are a strict validator for Hindi/Urdu/Hinglish/English construction logs. "
        "You WILL NOT delete, merge, reorder, or add rows. Keep the array length identical. "
        "For each row, correct only if clearly wrong or missing:\n"
        " - material: choose the closest from the allowed materials list.\n"
        " - unit: infer from the material and context, prefer material-appropriate units.\n"
        " - quantity: if clearly a number with unit context, fill a numeric value (float).\n"
        "If unsure, keep the original values.\n\n"
        "Return ONLY a JSON array of row objects (no markdown, no prose)."
    )

    # Give the model allowed values + input
    user_payload = {
        "allowed_materials": _ALLOWED_MATERIALS,
        "allowed_units": _ALLOWED_UNITS,
        "source_text": source_text,
        "rows": rows,
    }

    url = f"{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
    headers = {"Content-Type": "application/json", "api-key": api_key}
    body = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": (
                "Allowed materials: [" + materials_hint + "].\n"
                "Allowed units: [" + units_hint + "].\n"
                "Input JSON:\n" + json.dumps(user_payload, ensure_ascii=False)
            )},
        ],
        "temperature": 0.0,
        # If your Azure deployment supports JSON mode, uncomment the next line:
        # "response_format": {"type": "json_object"},
        "max_tokens": 800,
    }

    edited_rows = None
    try:
        resp = requests.post(url, headers=headers, json=body, timeout=60)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]

        # Some models return raw JSON array; others wrap it in a dict or code block
        try:
            parsed = json.loads(content)
        except Exception:
            # Strip possible markdown fences then try again
            content_stripped = content.strip().strip("`").strip()
            # If response looks like {"rows":[...]}
            if content_stripped.startswith("{"):
                parsed = json.loads(content_stripped)
            else:
                parsed = json.loads(content_stripped)

        if isinstance(parsed, dict) and "rows" in parsed and isinstance(parsed["rows"], list):
            edited_rows = parsed["rows"]
        elif isinstance(parsed, list):
            edited_rows = parsed
    except Exception as e:
        print("Azure validator failed:", repr(e))
        try:
            # print the first ~300 chars of the response to help debugging
            print("Azure response peek:", resp.text[:300])  # type: ignore
        except Exception:
            pass

    if not isinstance(edited_rows, list):
        return rows

    # Enforce same length
    n = len(rows)
    if len(edited_rows) != n:
        # pad/trim
        if len(edited_rows) < n:
            edited_rows = edited_rows + [{} for _ in range(n - len(edited_rows))]
        else:
            edited_rows = edited_rows[:n]

    # Sanitize merged rows against originals
    final_rows: List[Dict[str, Any]] = []
    for i in range(n):
        final_rows.append(_sanitize_row(edited_rows[i], rows[i]))

    return final_rows
