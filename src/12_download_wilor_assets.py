"""Download WiLoR's model files into the WiLoR folder.   python 12_download_wilor_assets.py C:\\path\\to\\WiLoR"""
# sys: the folder given on the command line; urllib: download.
import sys, urllib.request
# Path: file paths.
from pathlib import Path
# WiLoR's pretrained_models folder (created if needed).
d = Path(sys.argv[1]) / "pretrained_models"; d.mkdir(exist_ok=True)
# Download address.
base = "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/"
# Hand detector and pretrained WiLoR weights:
for f in ["detector.pt", "wilor_final.ckpt"]:
    # download each one.
    print("downloading", f, "(big, be patient)"); urllib.request.urlretrieve(base + f, d / f)
# The MANO hand model must be downloaded separately from the MANO website.
print("done. Now put MANO_RIGHT.pkl in", Path(sys.argv[1]) / "mano_data")
