from model import input_tensor
import torch,cv2,numpy as np
from torch.nn import functional as F
SIZE=384
def features(net,views):
    tr=[net.encoder_translayer(views['image'+s]) for s in ('1.5','1.0','0.5')]
    out=[layer(l=l,m=m,s=s,return_feats=True) for layer,l,m,s in zip(net.merge_layers,*tr)]
    return out

def decode(net,fs):
    x=net.d5(fs[0])
    for layer,f in zip([net.d4,net.d3,net.d2,net.d1],fs[1:]):x=layer(F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)+f)
    x=F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)
    return net.out_layer_01(net.out_layer_00(x)).sigmoid()[0,0].cpu().numpy()

def original(net,rgb):
    v=input_tensor(rgb,next(net.parameters()).device);return net(data=v).sigmoid()[0,0].cpu().numpy()

def estimates(net,rgb,include_outer=True):
    h,w=rgb.shape[:2];v=input_tensor(rgb,next(net.parameters()).device);pyramid=features(net,v);basefeatures=[a for a,_ in pyramid]
    p=decode(net,basefeatures)
    bank={'p':p}
    for name,levels,branch in [('large_deep',(0,1,2),'l'),('small_deep',(0,1,2),'s'),('large_fine',(3,4),'l'),('small_fine',(3,4),'s')]:
        vals=basefeatures.copy()
        for k in levels:
            f,info=pyramid[k];vals[k]=.55*f+.45*info[branch]
        bank[name]=decode(net,vals)
    im=cv2.resize(rgb,(SIZE,SIZE))
    if include_outer:
        bank['flip']=np.ascontiguousarray(original(net,rgb[:,::-1])[:,::-1])
        pad=32
        broad=cv2.copyMakeBorder(im,pad,pad,pad,pad,cv2.BORDER_REFLECT_101)
        zb=original(net,broad);bank['broad']=cv2.resize(zb,(SIZE+2*pad,)*2)[pad:-pad,pad:-pad]
    fg=(p>max(.25,float(p.max())*.5)).astype('uint8')
    _,labels,stats,_=cv2.connectedComponentsWithStats(fg)
    selected=[]
    for n in (1+np.argsort(-stats[1:,4]))[:3]:
        if stats[n,4]>=max(16,.025*fg.sum()):selected.append(n)
    if not selected:box=[SIZE//4,SIZE//4,3*SIZE//4,3*SIZE//4]
    else:
        yy,xx=np.where(np.isin(labels,selected));box=[min(xx),min(yy),max(xx)+1,max(yy)+1]
    x0,y0,x1,y1=box
    for key,margin in [('near',.15),('wide',.45)]:
        pad=max(16,round(max(x1-x0,y1-y0)*margin))
        x0s,y0s=max(0,int(x0)-pad),max(0,int(y0)-pad);x1s,y1s=min(SIZE,int(x1)+pad),min(SIZE,int(y1)+pad)
        src=rgb[round(h*y0s/SIZE):max(round(h*y0s/SIZE)+1,round(h*y1s/SIZE)),round(w*x0s/SIZE):max(round(w*x0s/SIZE)+1,round(w*x1s/SIZE))]
        zv=original(net,np.ascontiguousarray(src));proj=p.copy()
        proj[y0s:y1s,x0s:x1s]=cv2.resize(zv,(x1s-x0s,y1s-y0s))
        bank[key]=proj
        yy,xx=np.mgrid[:SIZE,:SIZE]
        dd=np.minimum(np.minimum(xx-x0s,x1s-1-xx),np.minimum(yy-y0s,y1s-1-yy))
        bank[key+'_valid']=np.clip(dd/16,0,1).astype('float32')
    bank['gray']=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('float32')/255
    return bank
