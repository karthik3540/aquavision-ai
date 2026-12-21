"""Small transfer experiment. Train on DB2 only, stop on DB3, never read DB4."""
import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import TRAIN, VALID, load, patches
from .train import Net, Export

# Approximate body extents on first frames scaled to 160 x 120.
EXTRA = {4:(30,2,52,82),16:(14,0,95,19),31:(34,0,100,54),
         32:(42,0,90,65),36:(47,42,82,120),39:(51,57,99,120),
         41:(15,0,84,40),48:(31,67,79,120),53:(55,60,114,120)}

def scene(cuts, rng, size=112, count=None, mesh=None):
    u=rng.uniform
    im=cv2.resize(u(-20,20,(4,4)).astype('f'),(size,size))+u(100,226)
    if mesh if mesh is not None else rng.rand()<.27:
        spacing=rng.randint(4,14)
        im[rng.randint(spacing)::spacing]-=u(3,25)
        im[:,rng.randint(spacing)::spacing]-=u(3,25)
    for _ in range(rng.randint(5)):
        cv2.line(im,tuple(rng.randint(size,size=2)),tuple(rng.randint(size,size=2)),
                 u(60,246),rng.randint(1,6))
    for _ in range(rng.randint(35)):
        cv2.circle(im,tuple(rng.randint(size,size=2)),rng.randint(2),u(10,240),-1)
    target=np.zeros((5,size//4,size//4),'f')
    boxes=[]
    if count is None:
        count=int(rng.choice([0,1,1,2,2,3,4,6,8]))
    for _ in range(count*4):
        if len(boxes)>=count: break
        p=cuts[rng.randint(len(cuts))]
        if rng.rand()<.5:p=np.fliplr(p)
        h,w=p.shape
        scale=u(15,min(82,115/np.sqrt(max(1,count))))/max(h,w)
        m=cv2.getRotationMatrix2D((w/2,h/2),u(0,360),scale)
        m[:,2]+=u(8,size-8,2)-[w/2,h/2]
        blob=cv2.warpAffine(p,m,(size,size))
        x,y,bw,bh=cv2.boundingRect((blob>blob.max()*.22).astype('uint8'))
        if max(bw,bh)<11 or min(bw,bh)<3:continue
        cx,cy=(x+bw/2)/4,(y+bh/2)/4
        j,i=int(cx),int(cy)
        if target[4,max(i-1,0):i+2,max(j-1,0):j+2].any():continue
        overlaps=[max(0,min(x+bw,r)-max(x,l))*max(0,min(y+bh,b)-max(y,t))/
                  min(bw*bh,(r-l)*(b-t)) for l,t,r,b in boxes]
        if max(overlaps,default=0)>.55:continue
        boxes.append((x,y,x+bw,y+bh))
        target[:,i,j]=[cx-j-.5,cy-i-.5,np.log(bw/24),np.log(bh/24),1]
        im-=blob*u(.55,1.45)
    im=np.clip(im+rng.normal(0,u(0,6),im.shape),0,255).astype('uint8')
    if rng.rand()<.25:
        im=cv2.imdecode(cv2.imencode('.jpg',im,[1,rng.randint(65,96)])[1],0)
    return im,target,boxes


class Orbit(nn.Module):
    """Run a shared network on quarter turns and map proposals into the original frame."""
    def __init__(self,net):
        super().__init__()
        self.core=Export(net)

    def forward(self,image):
        rows=[]
        for k in range(4):
            z=image.transpose(2,3) if k%2 else image
            if k==1:z=z.flip(2)
            if k==2:z=z.flip((2,3))
            if k==3:z=z.flip(3)
            x,y,w,h,p=self.core(z).unbind(1)
            for _ in range(k): x,y,w,h=640-y,x,h,w
            rows.append(torch.stack((x,y,w,h,p),1))
        return torch.cat(rows,2)


def objective(net,cuts,rng,device):
    batch=[scene(cuts,rng) for _ in range(8)]
    x=torch.from_numpy(np.stack([b[0] for b in batch])[:,None]).to(device)/255
    t=torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
    z=net(x)
    mask=t[:,4:]
    focal=F.binary_cross_entropy_with_logits(z[:,4:],mask,reduction="none")*(z[:,4:].sigmoid()-mask).square()
    return (focal.sum()+((z[:,:4]-t[:,:4]).abs()*mask).sum())/mask.sum().clamp(min=1)


def run(root,out,checkpoint,epochs=6,resume=False):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(2026)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    train=patches(load(root,'DB2',TRAIN|EXTRA))
    val=patches(load(root,'DB3',VALID))
    out.mkdir(parents=True,exist_ok=True)
    net=Net().to(device)
    net.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.00065)
    history=[]
    if resume:
        s=torch.load(out/'last.pt',map_location=device,weights_only=True)
        history=s['history']
        net.load_state_dict(s['net'])
        opt.load_state_dict(s['optimizer'])
    for epoch in range(len(history),epochs):
        net.train()
        rng=np.random.RandomState(4100+epoch)
        losses=[]
        if epoch==4: opt.param_groups[0]['lr']*=.4
        for _ in range(50):
            opt.zero_grad()
            loss=objective(net,train,rng,device)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        net.eval()
        with torch.no_grad():
            rng=np.random.RandomState(123)
            score=float(np.mean([objective(net,val,rng,device).item() for _ in range(10)]))
        if score<min((v[1] for v in history),default=float('inf')):
            torch.save(net.state_dict(),out/'best.pt')
        history.append([float(np.mean(losses)),score])
        torch.save(dict(history=history,net=net.state_dict(),optimizer=opt.state_dict()),out/'last.pt')
        (out/'history.json').write_text(json.dumps(history))
        print(epoch+1,history[-1],flush=True)
        if epoch-np.argmin([v[1] for v in history])>=3:break
    net.cpu().eval()
    net.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True))
    for key,model in [('single',Export(net)),('orbit',Orbit(net))]:
        torch.onnx.export(model.eval(),torch.zeros(1,3,640,640),str(out/(key+'.onnx')),
                          opset_version=17,dynamo=False,input_names=['images'],output_names=['boxes'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['root','out','checkpoint']:ap.add_argument(k,type=Path)
    ap.add_argument('--resume',action='store_true')
    run(**vars(ap.parse_args()))

