# urllib: download a file from the internet.
import urllib.request
# Path: file paths.
from pathlib import Path
# Target folder: models/ in the project.
out = Path(__file__).resolve().parents[1] / "models"
# Create it if needed.
out.mkdir(exist_ok=True)
# Download address of MediaPipe's hand landmark model (the baseline every method is compared with).
url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
# File name on disk.
dest = out / "hand_landmarker.task"
# Download it.
urllib.request.urlretrieve(url, dest)
# Show where it was saved and its size.
print("Saved", dest, dest.stat().st_size // 1024, "KB")
