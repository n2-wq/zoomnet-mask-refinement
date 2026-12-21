from pathlib import Path
import importlib.util,sys,types
import numpy as np,torch,cv2
SRC=Path(__file__).resolve().parent/'vendor/ZoomNet'
def module(name,rel):
    spec=importlib.util.spec_from_file_location(name,SRC/rel)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def bare(name):
    obj=types.ModuleType(name);obj.__path__=[];sys.modules[name]=obj;return obj

def load_model(checkpoint, device):
    import timm,hashlib
    if 'zoom_author_network' not in sys.modules:
        bare('methods');bare('methods.module');bare('utils')
        module('methods.module.base_model','methods/module/base_model.py')
        module('methods.module.conv_block','methods/module/conv_block.py')
        ops=module('utils.ops','utils/ops/tensor_ops.py');reg=bare('utils.builder')
        reg.MODELS=types.SimpleNamespace(register=lambda:lambda cls:cls)
        net=module('zoom_author_network','methods/zoomnet/zoomnet.py')
    else:net=sys.modules['zoom_author_network']
    creator=timm.create_model
    def no_download(*args,**kwargs):
        kwargs['pretrained']=False
        return creator(*args,**kwargs)
    try:
        timm.create_model=no_download;model=net.ZoomNet()
    finally:timm.create_model=creator
    ck=Path(checkpoint)
    with ck.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='855cfe9fedc5bd64cdf75863f835b76d0cac53ec96cc14ed5522b4ee90cccb58'
    weights=torch.load(ck,map_location='cpu',weights_only=True)
    model.load_state_dict(weights,strict=True);return model.eval().to(device)

def input_tensor(rgb,device='cuda'):
    mean=np.array([.485,.456,.406],np.float32)*255;inv_std=1/(np.array([.229,.224,.225],np.float32)*255)
    im=(rgb.astype(np.float32)-mean)*inv_std
    return {'image'+str(s):torch.from_numpy(cv2.resize(im,(int(384*s),int(384*s)),interpolation=cv2.INTER_LINEAR).transpose(2,0,1).copy()).unsqueeze(0).to(device) for s in (.5,1.,1.5)}

def png8(prob,normalize=False):
    z=(prob*255).astype('uint8')
    if normalize:
        z=z/255
        if z.max()!=z.min():z=(z-z.min())/(z.max()-z.min())
        z=(z*255).astype('uint8')
    return z
