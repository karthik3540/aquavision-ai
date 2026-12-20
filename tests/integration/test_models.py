from pathlib import Path
import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.pipeline import crop, decode
from ml.contracts import Crop

ROOT = Path(__file__).resolve().parents[2]


def test_shipped_models():
    with TestClient(app) as c:
        assert all(v["available"] for v in c.get("/api/model-info").json().values())
        for sample in c.get("/api/samples").json():
            response=c.get(sample["url"])
            assert response.status_code==200
            file=("photo",response.content,response.headers["content-type"])
            task="analyze" if sample["mode"]=="tray" else "health-screen"
            r=c.post("/api/"+task,files={"file":file})
            assert r.status_code==200,r.text
            result=r.json()
            if task=="analyze":
                assert result["screening_performed"]
                assert result["total_prawns"]==len(result["prawns"])==sum(result["summary"].values())
                if sample["url"].endswith("group.jpg"):
                    assert len(result["prawns"])==3
            elif sample["url"].endswith("indicators.jpg"):
                assert result["screening_category"]=="white_spot_indicators"


def test_photo_orientation_and_overlap():
    exif=Image.Exif()
    exif[274]=6
    buf=io.BytesIO()
    Image.new("RGB",(320,240)).save(buf,format="JPEG",exif=exif)
    image=decode(buf.getvalue(),"image/jpeg")
    assert image.shape==(320,240,3)
    sample=crop(image,[(0,10,200,210),(50,10,230,210)],0)
    assert isinstance(sample,Crop) and sample.clipped
    assert sample.occlusion==.75
    assert np.shares_memory(sample.image,image)
