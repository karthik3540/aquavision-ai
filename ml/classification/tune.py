"""Fine-tune the final 1x1 convolution and classifier from v1 on cached spatial features."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np
import onnx
from onnx import helper,numpy_helper
import torch
from torch import nn
from scipy.optimize import minimize_scalar

from .dataset import raw
from .inference import session,normalize
from .train import probability
from .v2 import calibration,report,native


def source():
    data=Path('models/classification/model.onnx').read_bytes()
    if sha256(data).hexdigest()!='12b4c294a092d0ea7274223fa667f956463a2d2520cdda490d3f5df8c5401394':
        raise ValueError('Requires v1 classifier')
    return onnx.load_from_string(data)


def spatial(dataset,folder,cache,idx):
    path=folder/'spatial.npy'
    if path.exists():return np.load(path,mmap_mode='r')
    m=source()
    g=m.graph
    name=g.node[233].input[0]
    del g.node[233:]
    used={item for n in g.node for item in n.input}
    for item in list(g.initializer):
        if item.name not in used:g.initializer.remove(item)
    g.output[0].CopyFrom(helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,['N',320,7,7]))
    engine=session(m.SerializeToString())
    tmp=folder/'partial.npy'
    arr=np.lib.format.open_memmap(tmp,'w+',dtype='f',shape=(len(cache['y']),320,7,7))
    with raw(dataset) as archive:
        for j,i in enumerate(idx):
            image=cv2.imdecode(np.frombuffer(archive.read(cache['names'][i]),np.uint8),cv2.IMREAD_COLOR)
            x=normalize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            arr[i]=engine.run(None,{'x':x[None]})[0][0]
            if j%100==0:print('Features',j,flush=True)
    del arr
    tmp.replace(path)
    return np.load(path,mmap_mode='r')


def run(dataset,split_dir,out,epochs=6):
    torch.set_num_threads(2)
    torch.manual_seed(744)
    cv2.setNumThreads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out.mkdir(parents=True,exist_ok=True)
    with np.load(split_dir/'multilevel.npz') as f:
        cache={k:f[k] for k in ['names','y','groups']}
    splits=json.loads((split_dir/'split.json').read_text())
    lookup={n:i for i,n in enumerate(cache['names'])}
    train,val,test=[np.asarray([lookup[n] for n in splits[k]]) for k in ('train','validation','test')]
    assert not set(cache['groups'][train]) & set(cache['groups'][np.r_[val,test]])
    x=spatial(dataset,out,cache,np.r_[train,val])
    y=cache['y']
    m=source()
    init={a.name:a for a in m.graph.initializer}
    conv=nn.Conv2d(320,1280,1)
    head=nn.Linear(1280,4)
    pairs=[(conv.weight,'onnx::Conv_794'),(conv.bias,'onnx::Conv_795'),(head.weight,'w'),(head.bias,'b')]
    with torch.no_grad():
        for param,name in pairs:
            a=numpy_helper.to_array(init[name])
            param.copy_(torch.tensor(a.T if name=='w' else a))
    net=nn.Sequential(conv,nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),head).to(device)
    opt=torch.optim.AdamW([dict(params=conv.parameters(),lr=.00003),dict(params=head.parameters(),lr=.0003)],weight_decay=.01)
    best=float('inf')
    history=[]
    if (out/'last.pt').exists():
        ck=torch.load(out/'last.pt',map_location=device,weights_only=True)
        net.load_state_dict(ck['net'])
        opt.load_state_dict(ck['opt'])
        history=ck['history']
        best=min(history)
    loss=nn.CrossEntropyLoss(weight=torch.tensor(np.sqrt(len(train)/(4*np.bincount(y[train]))),device=device,dtype=torch.float))
    for epoch in range(len(history),epochs):
        net.train()
        conv.requires_grad_(epoch>0)
        if epoch==4:
            for group in opt.param_groups:group['lr']*=.25
        ids=np.random.default_rng(epoch+122).permutation(train)
        for k in range(0,len(ids),24):
            batch=ids[k:k+24]
            opt.zero_grad()
            scores=net(torch.from_numpy(x[batch]).to(device))
            value=loss(scores,torch.from_numpy(y[batch]).to(device))
            value.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            z=np.vstack([net(torch.from_numpy(x[val[k:k+24]]).to(device)).cpu().numpy() for k in range(0,len(val),24)])
        score=calibration(probability(z),y[val])['nll']
        history.append(score)
        if score<best:
            best=score
            torch.save(dict(net=net.state_dict(),logits=torch.from_numpy(z)),out/'best.pt')
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),history=history),out/'last.pt')
        print('Epoch',epoch,score,flush=True)
        if epoch-np.argmin(history)>=2:break
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(ck['net'])
    z=ck['logits'].numpy()
    t=float(minimize_scalar(lambda t:calibration(probability(z/t),y[val])['nll'],bounds=(.25,4),method='bounded').x)
    for param,name in [(conv.weight,'onnx::Conv_794'),(conv.bias,'onnx::Conv_795'),(head.weight,'w'),(head.bias,'b')]:
        a=param.detach().cpu().numpy()
        if name=='w':a=a.T
        if name in ('w','b'):a=a/t
        init[name].CopyFrom(numpy_helper.from_array(a.astype('f'),name))
    p=probability(z/t)
    clear=np.full(len(val),'clear')
    curve=[report(p,y[val],clear,c,[0]) for c in [.85,.875,.9,.925,.95]]
    chosen=next((r for r in curve if r['accepted_count']>=25 and r['accepted_accuracy']>=.9 and not r['abnormal_called_clear']),None)
    cut=chosen['threshold'] if chosen else .85
    stats=dict(validation_loss=history,temperature=t,passes_validation=bool(chosen),cut=cut,
               validation_before_quality=[{k:r[k] for k in ['threshold','accuracy','accepted_count','accepted_accuracy','abnormal_called_clear','calibration']} for r in curve])
    helper.set_model_props(m,{'threshold':str(cut)})
    onnx.checker.check_model(m)
    onnx.save(m,out/'model.onnx')
    engine=session(str(out/'model.onnx'))
    sample=np.zeros((1,3,224,224),'f')
    assert engine.run(None,{'x':sample})[0].shape==(1,4)
    (out/'selection.json').write_text(json.dumps(stats,indent=2))
    if chosen:
        with raw(dataset) as archive:
            issues,(p,),times=native(archive,cache['names'],test,[engine])
        stats['test']=report(p,y[test],issues,cut,times[0])
    (out/'metrics.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['dataset','split_dir','out']:p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))

