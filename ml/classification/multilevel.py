"""Collect intermediate texture responses and final semantic features, then train a regularized head."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnx
from onnx import helper
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedGroupKFold

from .train import backbone, extract, probability, export, SEED
from .v2 import calibration, native, report
from .inference import session
from .dataset import raw


def encoder(base):
    model=backbone(base)
    g=model.graph
    pooled=[g.output[0].name]
    channels=1280
    # Fixed graph revision checked in backbone(). Mean and strongest local response.
    for index,c in [(71,40),(115,80),(159,112),(218,192)]:
        assert g.node[index].op_type=='Add'
        for op in ['GlobalAveragePool','GlobalMaxPool']:
            name=op+str(index)
            g.node.append(helper.make_node(op,[g.node[index].output[0]],[name]))
            pooled.append(name+'_flat')
            g.node.append(helper.make_node('Flatten',[name],[pooled[-1]]))
            channels+=c
    g.node.append(helper.make_node('Concat',pooled,['multi'],axis=1))
    g.output[0].CopyFrom(helper.make_tensor_value_info('multi',onnx.TensorProto.FLOAT,['N',channels]))
    onnx.checker.check_model(model)
    return model


def train(x,y,tr,va):
    x=x.astype('d')
    mu=x[tr].mean(0)
    std=np.maximum(x[tr].std(0),.0001)
    z=(x-mu)/std
    priors=np.eye(4)[y[tr]].mean(0)
    trials=[]
    gram=z[tr]@z[tr].T
    for lam in [100,500,2000,8000]:
        alpha=np.linalg.solve(gram+lam*np.eye(len(tr)),np.eye(4)[y[tr]]-priors)
        w=(z[tr].T@alpha)/std[:,None]
        w=np.vstack((w,priors-mu@w))
        pred=x[va]@w[:-1]+w[-1]
        loss=lambda t:calibration(probability(pred/t),y[va])['nll']
        temp=float(minimize_scalar(loss,bounds=(.02,2),method='bounded').x)
        trials.append((loss(temp),lam,temp,w/temp,pred))
    _,lam,temp,w,pred=min(trials,key=lambda row:row[0])
    return w,dict(ridge=lam,temperature=temp,before=calibration(probability(pred),y[va]),
                  after=calibration(probability(pred/temp),y[va]),
                  validation_nll={str(r[1]):r[0] for r in trials})


def run(dataset,base,out):
    cv2.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=True)
    model=encoder(base)
    x,y,groups,_,names=extract(dataset,model,out/'multilevel.npz')
    va,te,*rest=[idx for _,idx in StratifiedGroupKFold(7,shuffle=True,random_state=SEED).split(x,y,groups)]
    tr=np.concatenate(rest)
    assert not (set(groups[tr])&set(groups[va]) or set(groups[te])&set(groups[np.r_[tr,va]]))
    (out/'split.json').write_text(json.dumps({k:names[idx].tolist() for k,idx in
        [('train',tr),('validation',va),('test',te)]},indent=2))
    w,fit=train(x,y,tr,va)
    np.savez(out/'head.npz',weights=w)
    export(model,w,.85,out/'model.onnx')
    engine=session(str(out/'model.onnx'))
    with raw(dataset) as archive:
        issues,(v,),times=native(archive,names,va,[engine])
        curve=[]
        for cut in [.70,.75,.8,.825,.85,.875,.9,.925,.95,.975]:
            r=report(v,y[va],issues,cut,times[0])
            curve.append({k:r[k] for k in ('threshold','accepted_count','accepted_accuracy','coverage','abnormal_called_clear')})
        # Require at least the baseline confidence floor and observed validation precision.
        valid=[r for r in curve if r['threshold']>=.85 and r['accepted_count']>=20 and r['accepted_accuracy']>=.90]
        cut=valid[0]['threshold'] if valid else .85
        stats=dict(fit=fit,validation_curve=curve,passes_validation=bool(valid),
                   validation=report(v,y[va],issues,cut,times[0]))
        helper.set_model_props(model,{'threshold':str(cut)})
        onnx.save(model,out/'model.onnx')
        (out/'selection.json').write_text(json.dumps(stats,indent=2))
        print('Selection locked',cut,flush=True)
        issues,(test,),times=native(archive,names,te,[engine])
        stats['test']=report(test,y[te],issues,cut,times[0])
    (out/'metrics.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

