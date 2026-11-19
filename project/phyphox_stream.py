"""Read live accelerometer + gyroscope values from phyphox remote access.

Usage: python phyphox_stream.py http://10.0.0.213:8080
(use the address shown at the bottom of the phyphox screen; press ▶ in phyphox first)
"""
import sys
import time

import requests

URL = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://10.0.0.213:8080"
if not URL.startswith("http"):
    URL = "http://" + URL

cfg = requests.get(URL + "/config", timeout=5).json()
all_names = [b["name"] for b in cfg["buffers"]]
print("Experiment:", cfg.get("title"))
print("All buffers:", all_names)

# 3 acceleration axes and 3 rotation-rate axes, e.g. accX ... gyrZ
axes = [n for n in all_names
        if n[-1:] in ("X", "Y", "Z") and any(k in n.lower() for k in ("acc", "gyr"))]
if not axes:
    sys.exit("No acc/gyr buffers found. Check that the experiment records both sensors.")
print("Reading:", axes)

while True:
    d = requests.get(URL + "/get?" + "&".join(axes), timeout=5).json()
    vals = {n: d["buffer"][n]["buffer"][-1] for n in axes if d["buffer"][n]["buffer"]}
    print("  ".join(f"{n}={v:+7.3f}" for n, v in vals.items() if v is not None), end="\r")
    time.sleep(0.05)
