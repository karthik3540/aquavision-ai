"""Audit public raw images and lesion annotations without writing extracted photographs."""
from collections import Counter
from pathlib import Path
import argparse
import json
import zipfile
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from ml.classification.dataset import raw,images


def audit(path,labels,splits):
    cv2.setNumThreads(1)
    split=json.loads(splits.read_text())
    lookup={name:k for k,names in split.items() for name in names}
    groups={}
    hashes={}
    corners=[]
    near=0
    counts=Counter()
    seen=set()
    with raw(path) as archive:
        for image,y,group,name in images(archive):
            part=lookup[name]
            if groups.setdefault(group,part)!=part:raise ValueError("Group spans splits")
            seen.add(Path(name).stem)
            counts[part+str(y)]+=1
            thumb=cv2.resize(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),(9,8),interpolation=cv2.INTER_AREA)
            h=np.packbits(thumb[:,1:]>thumb[:,:-1]).tobytes()
            if hashes.setdefault(h,part)!=part:near+=1
            if part!='test':
                patch=np.concatenate([image[:40,:40],image[-40:,:40],image[:40,-40:],image[-40:,-40:]])
                x=patch.reshape(-1,3).astype(float)
                corners.append((np.r_[x.mean(0),x.std(0),np.percentile(x,[10,90],axis=0).ravel()],y,part))
    x,y,part=map(np.array,zip(*corners))
    tr=part=='train'
    # Baseline shortcut probe, never fit on validation or test.
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500))
    clf.fit(x[tr],y[tr])
    p=clf.predict(x[~tr])
    ann=Counter()
    regions=Counter()
    with zipfile.ZipFile(labels) as z:
        names=set(z.namelist())
        for name in sorted(names):
            if '__MACOSX' in name or not name.endswith('.txt') or '/labels/' not in name:continue
            ann['files']+=1
            if Path(name).stem not in seen:ann['unknown_source']+=1
            if name.replace('/labels/','/images/')[:-4]+'.jpg' not in names:ann['no_jpeg']+=1
            text=z.read(name).decode().splitlines()
            if not text:ann['empty']+=1
            for line in text:
                parts=line.split()
                if len(parts)!=5:ann['other_format']+=1;continue
                c,cx,cy,w,h=map(float,parts)
                if not(0<w<=1 and 0<h<=1 and w/2-.001<=cx<=1-w/2+.001 and h/2-.001<=cy<=1-h/2+.001):
                    ann['out_of_bounds']+=1
                regions[Path(name).parts[-3]+' class '+str(int(c))]+=1
    return dict(group_count=len(groups),split_class_counts=dict(counts),cross_split_dhash_collisions=near,
                corner_validation_accuracy=accuracy_score(y[~tr],p),corner_macro_f1=f1_score(y[~tr],p,average='macro'),
                majority_validation_accuracy=float((y[~tr]==np.bincount(y[tr]).argmax()).mean()),
                annotations=dict(ann),regions=dict(regions))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['data','labels','split','out']:p.add_argument(k,type=Path)
    a=p.parse_args()
    r=audit(a.data,a.labels,a.split)
    print(r)
    a.out.write_text(json.dumps(r,indent=2))

