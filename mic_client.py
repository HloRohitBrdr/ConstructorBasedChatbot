# mic_client.py
import sounddevice as sd
from scipy.io.wavfile import write
import tempfile, requests, os

API_URL = "http://127.0.0.1:8000/voice-ingest"

def record_and_send(duration=5, site="Site-1", validate_with_llm=True):
    fs = 44100
    print(f"🎙 Recording {duration}s... Speak now!")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()
    print("✅ Done")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        write(tmp.name, fs, audio)
        tmp_path = tmp.name

    with open(tmp_path, "rb") as f:
        files = {"file": (os.path.basename(tmp_path), f, "audio/wav")}
        data = {"site": site, "validate_with_llm": str(validate_with_llm).lower()}
        print("📤 Sending to API...")
        r = requests.post(API_URL, files=files, data=data)

    print("📥 Response:")
    try:
        print(r.json())
    except:
        print(r.text)
    os.remove(tmp_path)

if __name__ == "__main__":
    record_and_send(duration=5)
