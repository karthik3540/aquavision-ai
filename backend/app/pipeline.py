from collections import Counter
from dataclasses import asdict
from io import BytesIO
from typing import get_args
from uuid import uuid4
from time import perf_counter
import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from ml.contracts import Category, Crop, Screen

MAX_BYTES = 12 * 1024**2
cv2.setNumThreads(1)


class Individual(BaseModel):
    id: int
    bounding_box: tuple[int,int,int,int]
    detection_confidence: float = Field(ge=0,le=1)
    screening_category: Category
    classification_confidence: float | None = Field(ge=0,le=1)
    quality_status: str
    warnings: list[str]


class Analysis(BaseModel):
    analysis_id: str
    status: str
    width: int
    height: int
    total_prawns: int
    summary: dict[Category,int]
    prawns: list[Individual]
    screening_performed: bool
    processing_time_ms: int
    warnings: list[str]
    model_versions: dict[str,str|None]


def decode(raw, mime):
    if len(raw)>MAX_BYTES:
        raise HTTPException(413,"Choose an image under 12 MiB.")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG","PNG","WEBP"]) as im:
            if im.width*im.height>24_000_000 or max(im.size)>10000:
                raise HTTPException(413,"Use a photo up to 24 MP and 10000 pixels per side.")
            if im.get_format_mimetype()!=mime or getattr(im,'is_animated',False):
                raise HTTPException(415,"Upload a still JPEG, PNG or WebP with matching file type.")
            if min(im.size)<64:
                raise HTTPException(422,"Photo too small. Move closer and retake.")
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    except HTTPException:
        raise
    except (OSError,ValueError,SyntaxError,Image.DecompressionBombError) as exc:
        raise HTTPException(422,"Cannot decode photo. Try a different JPEG, PNG or WebP.") from exc


def crop(image, boxes, i, padding=.08):
    h,w=image.shape[:2]
    l,t,r,b=boxes[i]
    dx,dy=round((r-l)*padding),round((b-t)*padding)
    overlap=max((max(0,min(r,x2)-max(l,x1))*max(0,min(b,y2)-max(t,y1))
                 for j,(x1,y1,x2,y2) in enumerate(boxes) if j!=i),default=0)
    return Crop(image[max(0,t-dy):b+dy,max(0,l-dx):r+dx],
                overlap/((r-l)*(b-t)), l==0 or t==0 or r==w or b==h)


def analyze(image, models, task, started):
    detector, classifier = models['detection'],models['classification']
    if task=='health-screen':
        if not classifier:
            raise HTTPException(503,"Screening model unavailable.")
        return classifier.screen([Crop(image)])[0]
    if not detector:
        raise HTTPException(503,"Prawn detection model unavailable.")
    h,w=image.shape[:2]
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    if min(h,w)<160 or gray.std()<6 or cv2.Laplacian(gray,cv2.CV_32F).var()<2:
        raise HTTPException(422,"Too little detail. Retake in even light with the tray in focus.")
    detections=detector.detect(image)
    boxes=[d.bounding_box for d in detections]
    if len(boxes)>500 or any(not (0<=l<r<=w and 0<=t<b<=h) for l,t,r,b in boxes):
        raise HTTPException(422,"Could not isolate individuals. Photograph a smaller area.")
    screening=task=='analyze' and classifier is not None
    warnings=["Experimental models. Verify counts manually. Visual screening cannot confirm disease."]
    if not boxes:
        warnings.append("No prawns detected. Check focus and lighting before concluding the tray is empty.")
    if screening:
        screens=classifier.screen([crop(image,boxes,i) for i in range(len(boxes))]) if boxes else []
    else:
        reason="Screening model unavailable." if not classifier else "Count only."
        warnings.append(reason)
        screens=[Screen('unable_to_assess',None,'not_screened',[reason]) for _ in boxes]
    rows=[Individual(id=i,**asdict(d),**asdict(s)) for i,(d,s) in
          enumerate(zip(detections,screens,strict=True),1)]
    counts=Counter(s.screening_category for s in screens)
    return Analysis(analysis_id=str(uuid4()),status='completed',width=w,height=h,
        total_prawns=len(rows),summary={k:counts[k] for k in get_args(Category)},prawns=rows,
        screening_performed=screening,processing_time_ms=round((perf_counter()-started)*1000),
        warnings=warnings,model_versions={k:getattr(m,'revision',None) for k,m in models.items()})

