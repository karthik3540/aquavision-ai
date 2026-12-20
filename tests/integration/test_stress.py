"""Stress checks on the real detector. Procedural backgrounds are not farm data."""
from pathlib import Path
import cv2
import numpy as np
from ml.detection.inference import Detector

root=Path(__file__).resolve().parents[2]


def test_experimental_stress():
    model=Detector(root/"models/detection/model.onnx")
    image=cv2.imread(str(root/"samples/group.jpg"))[:,:,::-1]
    mesh=np.full((480,640,3),160,np.uint8)
    mesh[::9]=95
    mesh[:,::9]=95
    inputs={"horizontal":image,"vertical":np.rot90(image),
            "blurred":cv2.GaussianBlur(image,(33,33),10),
            "empty_solid":np.full_like(mesh,160),"empty_mesh":mesh}
    counts={}
    for name,x in inputs.items():
        detected=model.detect(x)
        counts[name]=len(detected)
        for d in detected:
            l,t,r,b=d.bounding_box
            assert 0<=l<r<=x.shape[1] and 0<=t<b<=x.shape[0]
            assert 0<=d.detection_confidence<=1
    print(counts)
    assert counts["empty_solid"]==0
    assert counts["horizontal"]==3
