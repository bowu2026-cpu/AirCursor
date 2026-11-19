"""Save the current phyphox recording into data/<name>/ (Accelerometer.csv, Gyroscope.csv).

Usage: python save_recording.py <name> [phyphox address]
  Names starting with "B_" are click recordings (double wrist twists); anything else is non-click,
  e.g.  python save_recording.py B_bo_1      python save_recording.py C_bo_1
After saving, clear the data in phyphox before the next recording.
"""
import io
import os
import sys
import zipfile

import requests

if len(sys.argv) < 2:
    sys.exit(__doc__)
name = sys.argv[1]
url = (sys.argv[2] if len(sys.argv) > 2 else "http://10.0.0.213").rstrip("/")
if not url.startswith("http"):
    url = "http://" + url
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", name)
if os.path.exists(out):
    sys.exit(f"{out} already exists. Pick another name.")

requests.get(url + "/control?cmd=stop", timeout=5)
z = zipfile.ZipFile(io.BytesIO(requests.get(url + "/export?format=1", timeout=30).content))  # CSV, comma
os.makedirs(out)
for member in ("Accelerometer.csv", "Gyroscope.csv"):
    with open(os.path.join(out, member), "wb") as f:
        f.write(z.read(member))
with open(os.path.join(out, "Accelerometer.csv")) as f:
    lines = f.read().splitlines()
seconds = float(lines[-1].split(",")[0]) if len(lines) > 1 else 0.0
print(f"Saved {len(lines) - 1} samples ({seconds:.0f} s) to {out}")
print("Now clear the data in phyphox (trash icon) before the next recording.")
