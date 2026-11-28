import hashlib
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
MODEL = "vosk-model-small-en-us-0.15"
SHA256 = "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498"

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pip", "install", "vosk==0.3.45"], check=True)
    target = ROOT / "models"
    if not (target / MODEL / "am/final.mdl").is_file():
        target.mkdir(exist_ok=True)
        with urlopen(f"https://alphacephei.com/vosk/models/{MODEL}.zip", timeout=75) as download:
            data = download.read(43_000_000)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("The official speech-model download did not match its expected SHA-256.")
        import io
        with ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(target)
    print("Voice search is ready. Restart SteadyStep with launch_local.bat.")
