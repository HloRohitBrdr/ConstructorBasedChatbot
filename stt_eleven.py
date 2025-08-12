import os, requests

def transcribe_elevenlabs(file_bytes: bytes, mime_type: str = "audio/mpeg") -> str:
    """
    ElevenLabs STT → plain text.
    Update the endpoint/model_id if your plan uses different routes.
    """
    api_key = os.environ.get("ELEVEN_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ELEVEN_API_KEY env var")

    url = "https://api.elevenlabs.io/v1/speech-to-text"
    headers = {"xi-api-key": api_key}
    files = {"file": ("audio", file_bytes, mime_type)}
    data = {"model_id": "scribe_v1", "temperature": 0.0}

    r = requests.post(url, headers=headers, files=files, data=data, timeout=120)
    r.raise_for_status()
    j = r.json()
    return j.get("text") or j.get("transcript", {}).get("text", "")
