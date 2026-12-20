"""Restore release artifacts after an incomplete checkout."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

folder=Path(__file__).resolve().parents[1]/"models"
for key, entry in json.loads((folder/"manifest.json").read_text()).items():
    target=folder/key/"model.onnx"
    if target.exists():
        data=target.read_bytes()
    else:
        with urlopen(entry["url"],timeout=120) as response:
            data=response.read(32*1024**2)
    if hashlib.sha256(data).hexdigest()!=entry["sha256"]:
        raise SystemExit(f"Unexpected checksum: {key}. Preserve local weights before restoring.")
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(data)
    print(key,"verified")

