"""Acquire the exact public author weight/reference maps or the image/GT pairs on the selected fold."""
from pathlib import Path
import argparse,json,time,tempfile,os
from concurrent.futures import ThreadPoolExecutor
import requests
from audit import sha,check,resolve
from restore_roster import restore
ROOT=Path(__file__).resolve().parent
WEIGHT=("cod_zoomnet_r50_bs8_e40_2022-03-04.pth",58603811,"855cfe9fedc5bd64cdf75863f835b76d0cac53ec96cc14ed5522b4ee90cccb58")
OFFICIAL=("CVPR-2022-ZoomNet-COD.zip",58607584,"5bd67fac5dff90c78313193c85f13c4672c72f225773539ef37103d7b127be0c")
def asset(folder,spec):
 name,asset_id,expected=spec;dest=folder/name
 if dest.exists():
  check(sha(dest)==expected,f"file {dest} does not match publisher asset");return
 urls=[f"https://api.github.com/repos/lartpang/ZoomNet/releases/assets/{asset_id}?q={int(time.time())}",
       f"https://github.com/lartpang/ZoomNet/releases/download/v0.0.1/{name}"]
 errors=[]
 for url in urls:
  path=None
  try:
   with requests.get(url,stream=True,timeout=(12,90),headers={"Accept":"application/octet-stream"}) as req:
    req.raise_for_status()
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
     path=Path(f.name)
     for part in req.iter_content(1<<20):f.write(part)
   check(sha(path)==expected,f"SHA-256 check failed for {name}")
   try:dest.hardlink_to(path)
   except FileExistsError:check(sha(dest)==expected,"concurrent file mismatch")
   return
  except (requests.RequestException,ValueError) as error:errors.append(str(error))
  finally:
   if path is not None:path.unlink(missing_ok=True)
 raise RuntimeError(f"Unable to retrieve {name}: {errors}")
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data-root",type=Path,required=True)
 p.add_argument("--weights",action="store_true");p.add_argument("--reference-maps",action="store_true")
 p.add_argument("--split",choices=["fit","dev","confirm","camo_formal","chameleon"],nargs="+")
 a=p.parse_args();check(a.weights or a.reference_maps or a.split,"select at least one resource")
 root=a.data_root.resolve();root.mkdir(parents=True,exist_ok=True)
 if a.weights:asset(root,WEIGHT)
 if a.reference_maps:asset(root,OFFICIAL)
 if a.split:
  cfg=ROOT/"config/roster.json";check(sha(cfg)=="1c3e06a0c02f1a8933eb6f4f5ea6e4aff56e7af6a4dcea9ddaf23a4f590129b9","unexpected source roster")
  roster=json.loads(cfg.read_text());jobs={}
  if "chameleon" in a.split:
   external=ROOT/"config/chameleon_roster.json"
   check(sha(external)=="51ad3fd944df2063f6a6578316d823ebba8e2b01ac302c172c81d93106509d75","modified external roster")
   roster.update(json.loads(external.read_text()))
  for s in a.split:
   for r in roster[s]:
    for k in ["rgb","gt"]:jobs[r[k]]=r[k+"_sha"]
  with ThreadPoolExecutor(4) as pool:list(pool.map(lambda t:restore(root,*t,False),jobs.items()))
  print("Verified source files:",len(jobs))
if __name__=="__main__":main()
