"""Local farm benchmark. Inputs and overlays stay outside the repository."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import get_args
from PIL import Image, ImageDraw, ImageOps
import numpy as np

from backend.app.main import load_models
from backend.app.pipeline import crop
from ml.contracts import Category
from ml.detection.evaluate import iou, metrics


def inside(root,name):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path outside data folder")
    return path


def load_csv(root):
    with (root/'annotations.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    seen=set()
    farms={}
    for row in rows:
        split=row['split']
        farm=row['farm']
        if not farm or not row['session'] or split not in ('train','validation','test'):
            raise ValueError("Specify farm, session and split")
        if farms.setdefault(farm,split)!=split:
            raise ValueError("A farm spans splits")
        path=inside(root/'images',row['file'])
        if path.stat().st_size>12*1024**2:
            raise ValueError("Image exceeds app limit")
        digest=sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError("Duplicate image")
        seen.add(digest)
        if int(row['count'])<0:raise ValueError("Negative count")
    return rows


def pair(boxes,detections):
    remaining=set(range(len(boxes)))
    pairs={}
    for j in sorted(range(len(detections)),key=lambda k:-detections[k].detection_confidence):
        overlap,i=max(((iou(boxes[i],detections[j].bounding_box),i) for i in remaining),default=(0,None))
        if overlap>=.5:
            pairs[j]=i
            remaining.remove(i)
    return pairs,remaining


def counts(items):
    errors=[r['predicted']-r['count'] for r in items]
    empty=[r['predicted'] for r in items if r['count']==0]
    return dict(images=len(items),MAE=mean(map(abs,errors)),bias=mean(errors),
                exact=errors.count(0)/len(items),empty_false_positive_rate=(
                    sum(n>0 for n in empty)/len(empty) if empty else None))


def evaluate(root,out,models,split='test',threshold=.3):
    rows=load_csv(root)
    if not models['detection']:raise ValueError("Detector unavailable")
    out.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    records=[]
    annotated=[]
    screening=[]
    for k,row in enumerate(rows):
        if row['split']!=split:continue
        with Image.open(inside(root/'images',row['file'])) as raw:
            if raw.width*raw.height>24_000_000:raise ValueError("Image too large")
            image=ImageOps.exif_transpose(raw).convert("RGB")
        w,h=image.size
        rgb=np.asarray(image)
        n=int(row['count'])
        start=perf_counter()
        proposals=models['detection'].detect(rgb,.01)
        ds=[d for d in proposals if d.detection_confidence>=threshold]
        elapsed=1000*(perf_counter()-start)
        entry=dict(file=row['file'],count=n,predicted=len(ds),ms=round(elapsed,2))
        records.append(entry)
        tags=['empty' if n==0 else 'low' if n<=5 else 'medium' if n<=15 else 'high']
        tags+=[f"{field}={row[field]}" for field in ('farm','phone','lighting','tray')]
        tags+=list(filter(None,row['tags'].split('|')))
        for tag in set(tags):groups[tag].append(entry)
        info=row.get('boxes','')
        if not info and n:continue
        truth=json.loads(inside(root/'boxes',info).read_text()) if info else []
        boxes=[item['xyxy'] for item in truth]
        if len(boxes)!=n or any(not(0<=l<r<=w and 0<=t<b<=h) for l,t,r,b in boxes):
            raise ValueError('Check count or box bounds for '+row['file'])
        annotated.append((boxes,proposals))
        pairs,missed=pair(boxes,ds)
        draw=ImageDraw.Draw(image)
        width=max(2,max(w,h)//480)
        for i in missed:draw.rectangle(boxes[i],outline='cyan',width=width)
        detected=[d.bounding_box for d in ds]
        screens=models['classification'].screen([crop(rgb,detected,i) for i in range(len(ds))]) if models['classification'] else []
        for j,box in enumerate(detected):
            color='red' if j not in pairs else 'lime'
            if j in pairs and screens:
                label=truth[pairs[j]].get('category')
                if label:
                    if label not in get_args(Category)[:4]:raise ValueError('Unknown reference category')
                    prediction=screens[j].screening_category
                    screening.append(dict(file=row['file'],truth=label,predicted=prediction,box=box))
                    if prediction!=label:
                        color='yellow' if prediction=='unable_to_assess' else 'magenta'
                        draw.text((box[0],max(0,box[1]-16)),label+' -> '+prediction,fill=color)
            draw.rectangle(box,outline=color,width=width)
        image.save(out/f'overlay-{k:04}.jpg',quality=92)
        entry.update(overlay=f'overlay-{k:04}.jpg',missed=len(missed),extra=len(ds)-len(pairs))
    if not records:raise ValueError('No rows for selected split')
    accepted=[s for s in screening if s['predicted']!='unable_to_assess']
    report=dict(split=split,counts=counts(records),by_group={t:counts(items) for t,items in groups.items()},
                detection=metrics(annotated,threshold) if any(t for t,_ in annotated) else None,
                screened=len(screening),accepted=len(accepted),
                accepted_accuracy=mean(int(s['truth']==s['predicted']) for s in accepted) if accepted else None,
                models={k:getattr(v,'revision',None) for k,v in models.items()},
                images=records,crops=screening)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--split',choices=['test','validation'],default='test')
    args=p.parse_args()
    threshold=json.loads((args.models/'manifest.json').read_text())['detection']['threshold']
    print(evaluate(args.root,args.out,load_models(args.models),args.split,threshold)['counts'])

