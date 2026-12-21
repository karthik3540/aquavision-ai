"""Select on DB3, then report one locked DB4 comparison."""
import json
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np
import onnx

from .dataset import load, patches, TEST, VALID
from .evaluate import evaluate, metrics, iou
from .inference import Detector
from .v2_train import scene


def stress(root,part,labels,seed):
    cuts=patches(load(root,part,labels))
    rng=np.random.RandomState(seed)
    scenes=[]
    for n in [0,0,1,3,5,8,12,15,20,25,30,35,45,50,55]:
        image,_,boxes=scene(cuts,rng,160,n,n%2==0)
        frame=cv2.resize(image,(640,640))
        scenes.append(([tuple(4*i for i in b) for b in boxes],cv2.cvtColor(frame,cv2.COLOR_GRAY2RGB)))
    return scenes


def rotation(root,part,labels):
    photos=[]
    for n,box in labels.items():
        image=cv2.imread(str(Path(root)/part/f's{n}_1.png'))[:,:,::-1]
        l,t,r,b=[4*i for i in box]
        for k in range(4):
            photos.append(([(l,t,r,b)],image))
            l,t,r,b=t,image.shape[1]-r,b,image.shape[1]-l
            image=np.rot90(image)
    return photos


def infer(path,photos):
    d=Detector(path)
    return [(truth,d.detect(im,.01)) for truth,im in photos]


def summarize(rows,cut,rotate=False):
    scores=metrics(rows,cut)
    counts=[sum(d.detection_confidence>=cut for d in ds) for _,ds in rows]
    if rotate:
        scores['consistent_counts']=float(np.mean([len(set(counts[i:i+4]))==1 for i in range(0,len(rows),4)]))
        scores['all_angles_correct']=float(np.mean([counts[i:i+4]==[1]*4 for i in range(0,len(rows),4)]))
    else:
        scores['by_scene']=[dict(actual=len(truth),predicted=count) for (truth,_),count in zip(rows,counts)]
        subset=[row for row in rows if any(iou(b,c)>.05 for j,b in enumerate(row[0]) for c in row[0][:j])]
        if subset:scores['overlap_scenes']=metrics(subset,cut)
    return scores


def run(root,out):
    cv2.setNumThreads(1)
    val=rotation(root,'DB3',VALID)
    synth=stress(root,'DB3',VALID,417)
    trials=[]
    for kind in ['single','orbit']:
        path=out/(kind+'.onnx')
        onnx.checker.check_model(str(path))
        rows=infer(path,val)
        scenes=infer(path,synth)
        for cut in [.20,.25,.30,.35,.40,.45,.50]:
            a=summarize(rows,cut,True)
            b=summarize(scenes,cut)
            # Equal contribution of validation photos and simulated scenes.
            def f1(d):
                return 2*d['precision']*d['recall']/max(1e-8,d['precision']+d['recall'])
            utility=.4*f1(a)+.4*f1(b)+.1*a['all_angles_correct']+.1*b['exact']
            trials.append(dict(kind=kind,cutoff=cut,utility=utility,real=a,synthetic=b))
    winner=max(trials,key=lambda t:t['utility'])
    shutil.copyfile(out/(winner['kind']+'.onnx'),out/'model.onnx')
    (out/'selection.json').write_text(json.dumps(trials,indent=2))
    print('Locked',winner['kind'],winner['cutoff'],flush=True)
    scores=dict(validation=winner)
    photos=rotation(root,'DB4',TEST)
    simulated=stress(root,'DB4',TEST,643)
    for version,path,cut in [('v1',Path('models/detection/model.onnx'),.30),('v2',out/'model.onnx',winner['cutoff'])]:
        original=evaluate(root,path,'DB4',cut)
        scores[version]=dict(original=original,rotation=summarize(infer(path,photos),cut,True),
                             synthetic=summarize(infer(path,simulated),cut))
        print(version,original,flush=True)
    (out/'metrics.json').write_text(json.dumps(scores,indent=2))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

