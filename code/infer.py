"""Predict grayscale probability PNGs from a single RGB file or a folder of RGB images."""
import argparse
import hashlib
import json
from pathlib import Path
import os
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
from features import estimates
from frozen import predict_from_bank
from candidates import candidates
from model import load_model, png8


HERE = Path(__file__).resolve().parent
PRIMARY = ("baseline", "A", "B", "AB")
SUPPORTED = {".jpg", ".png", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

def load_config():
    cfg=HERE/"config"
    return (json.loads((cfg/"frozen_scales.json").read_text()),np.load(cfg/"fit_histogram.npy",allow_pickle=False),
            json.loads((cfg/"candidate_scales.json").read_text()))

def read_rgb(path):
    bgr=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if bgr is None:raise ValueError(f"Unreadable RGB image: {path}")
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

def extract_bank(net,rgb,include_outer=True):
    with torch.inference_mode():
        bank=estimates(net,rgb,include_outer=include_outer)
    packed={}
    for key,value in bank.items():
        if value.shape!=(384,384) or not np.isfinite(value).all():raise ValueError(f"invalid {key} feature")
        packed[key]=value if key=="p" else np.rint(65535*np.clip(value,0,1)).astype("uint16")
    return packed

def unpack(packed):
    return {k:v if k=="p" else v.astype("float32")/65535 for k,v in packed.items()}

def render(bank,mode,cfg):
    coef,hist,candidate_scales=cfg
    if mode=="directional":
        from directional import components
        p,updates=components(bank)
        scales=json.loads((HERE/"config/directional_fit_scales.json").read_text())
        yield "baseline",p
        for name,delta in updates.items():
            k=scales[name]["scale"]
            if name in ("A","B","AB"):
                yield name,np.clip(p+k*delta,0,1)
            else:
                fixed=coef["imageB" if name.startswith("AB_") else "B"]
                yield name+"_fit",np.clip(p+k*delta,0,1)
                yield name+"_equal",np.clip(p+fixed*delta,0,1)
    elif mode=="candidates":
        yield "baseline",bank["p"]
        for name,candidate,control in candidates(bank):
            for tag,delta in [(name,candidate),(name+"_direct",control)]:
                yield tag,np.clip(bank["p"]+candidate_scales[tag]["scale"]*delta,0,1)
    else:
        values=predict_from_bank(bank,coef,hist)
        for key in (PRIMARY if mode=="primary" else values):yield key,values[key]

def native_png(prob,size):
    return png8(cv2.resize(prob,size,interpolation=cv2.INTER_LINEAR),normalize=False)

def write_png(path,mask):
    path.parent.mkdir(parents=True,exist_ok=True)
    success,stream=cv2.imencode(".png",mask)
    if not success:raise IOError(f"Could not encode {path}")
    with NamedTemporaryFile(dir=path.parent,delete=False) as out:
        tmp=Path(out.name)
        try:
            out.write(stream.tobytes())
        except BaseException:
            tmp.unlink(missing_ok=True);raise
    try:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

def configure():
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False

def images(input_path,out):
    if input_path.is_file():return [(input_path,Path(input_path.with_suffix(".png").name))]
    if not input_path.is_dir():raise FileNotFoundError(input_path)
    if out.resolve().is_relative_to(input_path.resolve()):
        raise ValueError("Choose an output folder outside the input image tree")
    items=[(p,p.relative_to(input_path).with_suffix(".png")) for p in sorted(input_path.rglob("*")) if p.is_file() and p.suffix.lower() in SUPPORTED]
    paths=[str(rel).casefold() for _,rel in items]
    if not paths or len(paths)!=len(set(paths)):raise ValueError("No images, or colliding basenames after PNG conversion")
    return items

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path,required=True);cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--weights",type=Path,required=True)
    cli.add_argument("--mode",choices=["primary","controls","candidates","directional"],default="primary")
    cli.add_argument("--device",default="cuda");args=cli.parse_args()
    items=images(args.input,args.out);configure();model=load_model(args.weights,args.device);cfg=load_config()
    for i,(path,relative) in enumerate(items,1):
        rgb=read_rgb(path);bank=unpack(extract_bank(model,rgb,include_outer=args.mode=="candidates"))
        for name,value in render(bank,args.mode,cfg):
            write_png(args.out/name/relative,native_png(value,rgb.shape[:2][::-1]))
        print(f"{i}/{len(items)} {relative}",flush=True)
if __name__=="__main__":main()
