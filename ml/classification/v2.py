"""Validation-selected kernel head on EfficientNet embeddings. No test selection."""
from collections import Counter
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedGroupKFold

from .dataset import raw
from .evaluate import metrics
from .inference import normalize, quality, session, Crop
from .train import backbone, extract, probability, SEED


def calibration(probs,y):
    conf=probs.max(1)
    right=probs.argmax(1)==y
    bins=np.minimum(9,(10*conf).astype(int))
    return dict(ece10=float(sum(abs((right[bins==i]-conf[bins==i]).sum()) for i in range(10))/len(y)),
                nll=float(-np.log(np.maximum(1e-12,probs[np.arange(len(y)),y])).mean()),
                brier=float(((probs-np.eye(4)[y])**2).sum(1).mean()))


def kernel(a,b,scale):
    dist=(a*a).sum(1,keepdims=True)+(b*b).sum(1)[None]-2*(a@b.T)
    return np.exp(-np.maximum(0,dist)*scale)


def fit(x,y,tr,va):
    refs=x[tr].astype('d')
    norm=2*refs.var(0).sum()
    trials=[]
    for gamma in [.25,1.,2.]:
        scale=gamma/norm
        gram=kernel(refs,refs,scale)
        v=kernel(x[va].astype('d'),refs,scale)
        for reg in [.03,.3]:
            alpha=np.linalg.solve(gram+reg*np.eye(len(tr)),np.eye(4)[y[tr]])
            scores=v@alpha
            def loss(t):
                return calibration(probability(scores/t),y[va])['nll']
            t=float(minimize_scalar(loss,bounds=(.02,1),method='bounded').x)
            trials.append((loss(t),scale,t,alpha,scores,reg))
    _,scale,t,alpha,scores,reg=min(trials,key=lambda item:item[0])
    return refs,scale,alpha/t,dict(temperature=t,ridge=reg,scale=scale,
        before=calibration(probability(scores),y[va]),after=calibration(probability(scores/t),y[va]),
        trials=[dict(nll=a,scale=b,temperature=c,ridge=f) for a,b,c,_,_,f in trials])


def export(model,refs,scale,weights,threshold,path):
    g=model.graph
    x=g.output[0].name
    for name,arr in [('support',2*scale*refs.T),('neg_norm',-scale*(refs*refs).sum(1)),
                     ('factor',-scale),('coeff',weights)]:
        g.initializer.append(numpy_helper.from_array(np.asarray(arr,dtype='f'),name))
    g.initializer.append(numpy_helper.from_array(np.array([1],dtype='int64'),'channel_axis'))
    for op,args,out in [('Mul',[x,x],'square'),('ReduceSum',['square','channel_axis'],'sum_square'),
                        ('Mul',['sum_square','factor'],'term'),('MatMul',[x,'support'],'dot'),
                        ('Add',['dot','neg_norm'],'offset'),('Add',['offset','term'],'negative_distance'),
                        ('Exp',['negative_distance'],'kernel'),('MatMul',['kernel','coeff'],'logits')]:
        g.node.append(helper.make_node(op,args,[out]))
    g.output[0].CopyFrom(helper.make_tensor_value_info('logits',onnx.TensorProto.FLOAT,['N',4]))
    helper.set_model_props(model,{'threshold':str(threshold)})
    onnx.checker.check_model(model)
    onnx.save(model,path)


def native(archive,names,idx,engines):
    issues,outputs,timings=[],[[] for _ in engines],[[] for _ in engines]
    for i in idx:
        b=np.frombuffer(archive.read(names[i]),np.uint8)
        img=cv2.cvtColor(cv2.imdecode(b,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        start=perf_counter()
        issue=quality(Crop(img))
        issues.append(issue[0] if issue else 'clear')
        inp=normalize(img)[None]
        prep=perf_counter()-start
        for j,engine in enumerate(engines):
            start=perf_counter()
            outputs[j].append(engine.run(None,{'x':inp})[0][0])
            timings[j].append((prep+perf_counter()-start)*1000)
    return np.array(issues),[probability(np.stack(o)) for o in outputs],timings


def report(p,y,issues,cut,times):
    clear=issues=='clear'
    result=metrics(y,p,clear,cut)
    reason=Counter(issues[~clear].tolist())
    reason['uncertain']=int((clear & (p.max(1)<cut)).sum())
    result.update(threshold=cut,calibration=calibration(p,y),quality_rejections=dict(reason),
                  coverage=1-result['unable_rate'],mean_ms=float(np.mean(times)),p95_ms=float(np.percentile(times,95)))
    accepted=clear & (p.max(1)>=cut)
    result['abnormal_called_clear']=int((accepted & (y!=0) & (p.argmax(1)==0)).sum())
    return result


def run(dataset,base,out):
    cv2.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=True)
    model=backbone(base)
    x,y,groups,_,names=extract(dataset,model,out/'features.npz')
    folds=StratifiedGroupKFold(7,shuffle=True,random_state=SEED)
    va,te,*rest=[idx for _,idx in folds.split(x,y,groups)]
    tr=np.concatenate(rest)
    assert not (set(groups[tr]) & set(groups[va]) or set(groups[te]) & set(groups[np.r_[tr,va]]))
    splits={k:names[idx].tolist() for k,idx in [('train',tr),('validation',va),('test',te)]}
    (out/'split.json').write_text(json.dumps(splits,indent=2))
    refs,scale,weights,fit_stats=fit(x,y,tr,va)
    np.savez(out/'head.npz',refs=refs,scale=scale,weights=weights)
    export(model,refs,scale,weights,.85,out/'model.onnx')
    v1=session('models/classification/model.onnx')
    v2=session(str(out/'model.onnx'))
    with raw(dataset) as archive:
        issues,(p1,p2),ts=native(archive,names,va,[v1,v2])
        curve=[]
        for cut in [.70,.75,.80,.825,.85,.875,.9,.925,.95,.975,.99]:
            r=report(p2,y[va],issues,cut,ts[1])
            curve.append({k:r[k] for k in ('threshold','accepted_count','accepted_accuracy','coverage','abnormal_called_clear')})
        # Conservative validation gate. No decrease below the v1 probability cutoff.
        valid=[r for r in curve if r['threshold']>=.85 and r['accepted_count']>=20
               and r['accepted_accuracy']>=.90 and r['abnormal_called_clear']==0]
        cut=valid[0]['threshold'] if valid else .99
        stats=dict(fit=fit_stats,validation_curve=curve,passes_validation=bool(valid),
                   validation_v1=report(p1,y[va],issues,.85,ts[0]),
                   validation=report(p2,y[va],issues,cut,ts[1]))
        helper.set_model_props(model,{'threshold':str(cut)})
        onnx.save(model,out/'model.onnx')
        (out/'selection.json').write_text(json.dumps(stats,indent=2))
        print('Locked validation selection',cut,curve,flush=True)
        issues,(p1,p2),ts=native(archive,names,te,[v1,v2])
        stats.update(test_v1=report(p1,y[te],issues,.85,ts[0]),test=report(p2,y[te],issues,cut,ts[1]))
    (out/'metrics.json').write_text(json.dumps(stats,indent=2))
    print(stats['test'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

