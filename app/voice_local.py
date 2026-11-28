import hashlib
import json
import os
from tempfile import gettempdir
from pathlib import Path
from shutil import copytree
from threading import Lock

MODEL_NAME = "vosk-model-small-en-us-0.15"
_MODEL = None
_LOAD_LOCK = Lock()


def model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    root = Path(__file__).resolve().parent
    candidates = [root / "models" / MODEL_NAME, root.parent / "steadystep_voice" / MODEL_NAME]
    location = next((path for path in candidates if (path / "am/final.mdl").is_file()), None)
    if location is None:
        return None
    with _LOAD_LOCK:
        if _MODEL is None:
            from vosk import Model, SetLogLevel
            SetLogLevel(-1)
            if os.name == "nt" and not str(location).isascii():
                base = Path(gettempdir())
                if not str(base).isascii():
                    raise RuntimeError("Install SteadyStep in a path with ASCII characters for voice search.")
                fingerprint = hashlib.sha256((location / "am/final.mdl").read_bytes()).hexdigest()[:12]
                cached = base / "SteadyStepVoice" / fingerprint / MODEL_NAME
                if not (cached / "ivector/final.ie").is_file():
                    copytree(location, cached, dirs_exist_ok=True)
                location = cached
            try:
                _MODEL = Model(str(location))
            except Exception as error:
                raise RuntimeError("Could not initialize the local voice model.") from error
    return _MODEL


def transcribe(pcm):
    acoustic_model = model()
    if acoustic_model is None:
        return None
    from vosk import KaldiRecognizer
    recognizer = KaldiRecognizer(acoustic_model, 16000)
    segments = []
    for start in range(0, len(pcm), 8000):
        if recognizer.AcceptWaveform(pcm[start:start + 8000]):
            segments.append(json.loads(recognizer.Result()).get("text", ""))
    segments.append(json.loads(recognizer.FinalResult()).get("text", ""))
    return " ".join(word for word in segments if word).strip()[:500]
