"""Recompute the 20 candidate/direct grid, the locked comparison or fit-stage coefficients."""
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
import cv2
import numpy as np

from audit import check, sha, resolve
from candidates import candidates
from frozen import changes, extract
from infer import HERE, PRIMARY, configure, extract_bank, load_config, load_model,native_png,read_rgb,render,unpack,write_png


CONTRASTS=[("A","baseline"),("B","baseline"),("AB","baseline"),("A","A_fixedhist"),("A","A_entropy"),("A","A_source"),
           ("B","B_agreement"),("B","B_confidence"),("AB","A"),("AB","B"),("AB","AB_fixedhist"),("AB","AB_entropy"),
           ("AB","AB_Bconfidence"),("AB","AB_Bagree")]
W=np.array([.25,.5,.75,1.])
def read_manifest(path):
    data=json.loads(path.read_text());return data.get("splits",data)

def save(path,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",newline="",encoding="utf8",dir=path.parent,delete=False) as out:
        writer=csv.DictWriter(out,list(records[0]));writer.writeheader();writer.writerows(records)
        temp=out.name
    os.replace(temp,path)

def bank_for(r,options,net):
    path=resolve(options.data_root,r["rgb"]);gtp=resolve(options.data_root,r["gt"])
    check(sha(path)==r["rgb_sha"] and sha(gtp)==r["gt_sha"],f"input mismatch for {r['id']}")
    gt=cv2.imread(str(gtp),cv2.IMREAD_GRAYSCALE)
    stamp=options.cache_stamp
    cached=options.cache/(r["rgb_sha"]+"_"+stamp+".npz") if options.cache else None
    if cached and cached.is_file():
        with np.load(cached,allow_pickle=False) as f:packed={k:f[k] for k in f}
    else:
        rgb=read_rgb(path)
        if rgb.shape[:2]!=gt.shape:
            check(list(rgb.shape[:2])==r.get("image_hw") and list(gt.shape)==r.get("hw"),"unregistered size difference")
        packed=extract_bank(net,rgb,include_outer=options.mode in ("refit","candidates"))
        if cached:
            cached.parent.mkdir(parents=True,exist_ok=True)
            with NamedTemporaryFile(dir=cached.parent,delete=False) as tmp:
                np.savez_compressed(tmp,**packed);p=Path(tmp.name)
            os.replace(p,cached)
    return unpack(packed),gt

def scores(pred,gt):
    from py_sod_metrics import MAE,Smeasure,WeightedFmeasure
    s=Smeasure();f=WeightedFmeasure();m=MAE()
    for obj in [s,f,m]:obj.step(pred,gt)
    return dict(S=float(s.get_results()["sm"]),wF=float(f.get_results()["wfm"]),MAE=float(m.get_results()["mae"]))

def summarize(records,dest,mode):
    save(dest/"per_target.csv",records)
    grouped={n:[r for r in records if r["model"]==n] for n in sorted({r["model"] for r in records})}
    names=["S","wF","MAE"]
    summary=[dict(model=n,n=len(rs),**{m:float(np.mean([r[m] for r in rs])) for m in names}) for n,rs in grouped.items()]
    save(dest/"summary.csv",summary)
    comparisons=CONTRASTS if mode=="controls" else [(n,"baseline") for n in grouped if n!="baseline"]
    if mode=="primary":comparisons += [("AB","A"),("AB","B")]
    if mode=="candidates":comparisons += [(n,n+"_direct") for n in grouped if n!="baseline" and not n.endswith("_direct")]
    tab={(r["id"],r["model"]):r for r in records};paired=[]
    if mode=="directional":
        comparisons=[(n,f"{n}_{q}_{how}") for n in ["B","AB"] for q in ["direction_mean","gap_half_neutral","gap_agreement"] for how in ["fit","equal"]]
        comparisons += [("B","baseline"),("AB","A")]
    for n,ref in comparisons:
        ids=sorted(r["id"] for r in grouped[n])
        d=np.array([[tab[i,n][m]-tab[i,ref][m] for m in names] for i in ids])
        rng=np.random.default_rng(761113)
        draws=np.concatenate([d[rng.integers(len(d),size=(min(128,6000-offset),len(d)))].mean(1)
                              for offset in range(0,6000,128)])
        ci=np.quantile(draws,[.025,.975],axis=0)
        item=dict(model=n,reference=ref,originals=len(ids))
        for k,m in enumerate(names):item.update({m:float(d[:,k].mean()),m+"_lo":float(ci[0,k]),m+"_hi":float(ci[1,k])})
        paired.append(item)
    save(dest/"paired.csv",paired)

def fit(options,net,rows):
    # Compute the fixed-histogram control distribution before scoring the different residual policies.
    quantiles=[]
    for r in rows:
        z,_=bank_for(r,options,net);_,_,budget,valid,_=extract(z)
        quantiles.append(np.quantile(budget[valid],np.linspace(0,1,257)) if valid.any() else np.full(257,.12))
    hist=np.mean(quantiles,axis=0);losses={"candidate":{},"budget":{}}
    for i,r in enumerate(rows,1):
        z,gt=bank_for(r,options,net);p=z["p"];y=cv2.resize((gt>128).astype("float32"),p.shape[::-1],interpolation=cv2.INTER_AREA)
        proposals={tag:val for n,d,c in candidates(z) for tag,val in [(n,d),(n+"_direct",c)]}
        for family,values in [("candidate",proposals),("budget",changes(z,hist))]:
            for n,d in values.items():
                row=[]
                for f in W.tolist():
                    out=np.clip(p+f*d,0,1)
                    row.append(float(np.mean(abs(out-y))+.5*np.mean((out-y)**2)))
                losses[family].setdefault(n,[]).append(row)
        print(f"fit {i}/{len(rows)}",flush=True)
    options.out.mkdir(parents=True,exist_ok=True)
    np.save(options.out/"fit_histogram.npy",hist)
    for family,filename in [("candidate","candidate_scales.json"),("budget","frozen_scales.json")]:
        result={}
        for n,rs in losses[family].items():
            raw=np.mean(rs,axis=0);weight=float(W[np.argmin(raw+.00025*(W-.6)**2)])
            result[n]={"scale":weight,"cost":raw.tolist()} if family=="candidate" else weight
        (options.out/filename).write_text(json.dumps(result,indent=2))
    frozen=load_config()
    ref=json.loads((options.out/"candidate_scales.json").read_text());obs=json.loads((options.out/"frozen_scales.json").read_text())
    agreement=dict(hist_max_abs=float(np.max(np.abs(hist-frozen[1]))),
        budget_scales_match=obs==frozen[0],candidate_scales_match=all(ref[n]["scale"]==v["scale"] for n,v in frozen[2].items()))
    (options.out/"fit_verification.json").write_text(json.dumps(agreement,indent=2))
    print(json.dumps(agreement))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights",type=Path,required=True);cli.add_argument("--data-root",type=Path,required=True)
    cli.add_argument("--roster",type=Path,default=HERE/"config/roster.json");cli.add_argument("--split",required=True)
    cli.add_argument("--mode",choices=["candidates","primary","controls","refit","directional"],default="controls")
    cli.add_argument("--out",type=Path,required=True);cli.add_argument("--cache",type=Path);cli.add_argument("--device",default="cuda")
    cli.add_argument("--write-primary-maps",action="store_true");cli.add_argument("--exclude",type=Path)
    options=cli.parse_args();options.data_root=options.data_root.resolve()
    rows=read_manifest(options.roster)[options.split];ids=[r["id"] for r in rows]
    check(len(ids)==len(set(ids)) and len(ids)>0,"need one row per original")
    options.out.mkdir(exist_ok=False,parents=True)
    if options.mode!="refit":
        check(md.version("pysodmetrics")=="1.6.2","this scoring entry expects PySODMetrics 1.6.2 (see separate paper evaluator)")
    else:
        check(options.split=="fit","coefficient fitting is restricted to the fit originals")
    cfg=load_config();configure();net=load_model(options.weights,options.device)
    stamp=hashlib.sha256()
    for p in [HERE/"model.py",HERE/"features.py",HERE/"infer.py",options.weights]:stamp.update(sha(p).encode())
    stamp.update(options.device.encode());stamp.update(str(options.mode in ("refit","candidates")).encode());options.cache_stamp=stamp.hexdigest()
    if options.mode=="refit":fit(options,net,rows);return
    result=[]
    for i,r in enumerate(rows,1):
        z,gt=bank_for(r,options,net)
        for n,prob in render(z,options.mode,cfg):
            out=native_png(prob,gt.shape[::-1])
            result.append(dict(id=r["id"],model=n,**scores(out,gt)))
            if options.write_primary_maps and n in PRIMARY:write_png(options.out/"predictions"/n/(r["id"]+".png"),out)
        print(f"{i}/{len(rows)} {r['id']}",flush=True)
    summarize(result,options.out,options.mode)
    if options.exclude:
        excl=set(json.loads(options.exclude.read_text())["excluded"])
        check(excl<=set(ids) and len(excl)<len(rows),"invalid exclusions for split")
        kept=[r for r in result if r["id"] not in excl];summarize(kept,options.out/"sensitivity",options.mode)

if __name__=="__main__":main()
