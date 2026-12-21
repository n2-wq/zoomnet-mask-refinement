"""Compute the author's original nine metrics on saved native PNGs using PySODMetrics 1.2.4."""
from argparse import ArgumentParser
from pathlib import Path
import importlib.metadata as md
import json,sys,csv,zipfile
import cv2,numpy as np
from model import module
from audit import sha,check

HERE=Path(__file__).resolve().parent
def main():
 cli=ArgumentParser(description=__doc__)
 cli.add_argument("--data-root",type=Path,required=True);cli.add_argument("--predictions",type=Path,required=True)
 cli.add_argument("--roster",type=Path,default=HERE/"config/roster.json");cli.add_argument("--split",default="camo_formal")
 cli.add_argument("--metrics-path",type=Path);cli.add_argument("--exclude",type=Path)
 cli.add_argument("--out",type=Path,required=True);cli.add_argument("--reference-zip",type=Path)
 a=cli.parse_args()
 if a.metrics_path:sys.path.insert(0,str(a.metrics_path.resolve()))
 check(md.version("pysodmetrics")=="1.2.4","install paper metrics as described in README.md")
 metrics=module("cod_paper_metrics","utils/recorder/metric_caller.py")
 raw=json.loads(a.roster.read_text());q=raw.get("splits",raw)[a.split];names={r["id"] for r in q}
 check(len(names)==len(q),"duplicate ID in source")
 excl=set(json.loads(a.exclude.read_text())["excluded"]) if a.exclude else set();check(excl<=names and len(excl)<len(q),"wrong exclusion set")
 result=[];refs=None
 if a.reference_zip:
  check(a.split=="camo_formal" and sha(a.reference_zip)=="5bd67fac5dff90c78313193c85f13c4672c72f225773539ef37103d7b127be0c","wrong author reference")
  refs=zipfile.ZipFile(a.reference_zip)
 for tag in ["baseline","A","B","AB"]+(["author_baseline"] if refs else []):
  full,clean=metrics.CalTotalMetric(),metrics.CalTotalMetric()
  for r in q:
   key=r["id"]+".png";gt=cv2.imread(str(a.data_root/r["gt"]),0)
   if tag=="author_baseline":p=cv2.imdecode(np.frombuffer(refs.read("CVPR-2022-ZoomNet-COD/camo_te/"+key),np.uint8),0)
   else:p=cv2.imread(str(a.predictions/tag/key),0)
   check(p is not None and gt is not None and p.shape==gt.shape,f"invalid prediction or GT {tag}/{key}")
   full.step(p,gt,key)
   if excl and r["id"] not in excl:clean.step(p,gt,key)
  for group,m,count in [("all",full,len(q))]+([("source_clean",clean,len(q)-len(excl))] if excl else []):
   result.append(dict(set=group,model=tag,n=count,**m.get_results(bit_width=8)))
 if refs:refs.close()
 a.out.parent.mkdir(parents=True,exist_ok=True)
 with a.out.open("x",newline="") as f:
  w=csv.DictWriter(f,list(result[0]));w.writeheader();w.writerows(result)
if __name__=="__main__":main()
