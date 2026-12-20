"""Read the original Mendeley archive in memory, never extract arbitrary paths."""
from collections import Counter
from hashlib import sha256
from contextlib import contextmanager
import tempfile
import shutil
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np

URL = "https://data.mendeley.com/public-api/zip/jhrtdj9txm/download/3"
LABELS = ("healthy", "wssv", "bg", "bgwssv")


@contextmanager
def raw(path):
    with zipfile.ZipFile(path) as outer:
        item, = [i for i in outer.infolist() if i.filename.endswith("/Raw Images.zip")]
        if item.file_size > 400_000_000:
            raise ValueError("Unexpected raw archive")
        with tempfile.TemporaryFile(dir=Path(path).parent) as tmp:
            with outer.open(item) as src:
                shutil.copyfileobj(src, tmp)
            with zipfile.ZipFile(tmp) as archive:
                yield archive


def read(archive, name):
    if archive.getinfo(name).file_size > 10_000_000:
        raise ValueError(name)
    data = archive.read(name)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image is not None else None


def images(archive):
    counts, seen = Counter(), {}
    for name in sorted(archive.namelist()):
        p = Path(name)
        if "__MACOSX" in p.parts or p.suffix.lower() not in (".jpeg", ".jpg", ".png"):
            continue
        label = LABELS.index(re.sub("[^a-z]", "", p.parent.name.lower()).replace("wssvbg", "bgwssv"))
        # ShrimpDiseaseBD_Summary.xlsx links multiple views under this prefix.
        group = re.split(r"[-_]img[-_]", p.stem.lower())[0]
        image = read(archive, name)
        if image is None:
            counts["corrupt"] += 1
            continue
        key = sha256(image).hexdigest()
        if key in seen:
            counts["duplicates"] += 1
            if seen[key] != label:
                raise ValueError(f"Conflicting labels at {name}")
            continue
        seen[key] = label
        counts[LABELS[label]] += 1
        yield image, label, group, name
    print("Source audit", dict(counts))


