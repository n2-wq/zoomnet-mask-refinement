"""Validate the packaged result grids and bootstrap estimates using only their stored per-original rows."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from audit import CANDIDATES,METRICS,check,rows,paired
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
CONTROLS={"baseline","A","B","AB","crop","A_fixedhist","A_entropy","A_source","B_agreement","B_confidence","AB_fixedhist","AB_entropy","AB_Bconfidence","AB_Bagree"}
def run(name,ids,expected):
    folder=ROOT/"results"/name;data=rows(folder/"per_target.csv");summary=rows(folder/"summary.csv")
    groups={k:[] for k in expected};seen=set()
    for r in data:
        pair=(r["id"],r["model"]);check(pair not in seen,"duplicate result: "+str(pair));seen.add(pair)
        check(r["model"] in groups,"unexpected model: "+r["model"]);groups[r["model"]].append(r)
    check({r["model"] for r in summary}==expected and len(summary)==len(expected),"summary coverage")
    for row in summary:
        n=row["model"];rs=groups[n];check({r["id"] for r in rs}==ids and int(row["n"])==len(ids),"original image set differs: "+n)
        for m in METRICS:
            a=np.array([float(r[m]) for r in rs]);check(np.isfinite(a).all() and abs(a.mean()-float(row[m]))<1e-9,"incorrect summary: "+n+" "+m)
    stats=folder/"paired.csv"
    if stats.exists():
        answer=paired(ROOT,SimpleNamespace(per_target=str((folder/"per_target.csv").relative_to(ROOT)),stats=str(stats.relative_to(ROOT)),groups=None,expect_pair=[],seed=761113,draws=6000,tolerance=1e-8))
    else:answer=dict(contrasts=0)
    print(name,len(ids),len(expected),len(data),answer["contrasts"])

def external():
    q=json.loads((ROOT/"config/chameleon_roster.json").read_text())["chameleon"]
    all_ids={r["id"] for r in q}
    overlap=json.loads((ROOT/"references/chameleon_source_overlap.json").read_text())
    check(len(all_ids)==76 and set(overlap["included"])==all_ids-set(overlap["excluded"]),"external source audit mismatch")
    for folder,ids in [("CHAMELEON",all_ids),("CHAMELEON_sensitivity",set(overlap["included"]))]:
        path=ROOT/"results"/folder
        src=rows(path/"per_target.csv")
        data={(r["id"],r["model"]):r for r in src}
        arms={"baseline","A","B","AB","author_map"}
        check(len(src)==len(data)==len(ids)*len(arms) and set(data)=={(i,n) for i in ids for n in arms},"external grid mismatch")
        summ=rows(path/"summary.csv")
        for r in summ:
            for m in METRICS:
                check(abs(np.mean([float(data[i,r["model"]][m]) for i in ids])-float(r[m]))<1e-9,"external summary mismatch")
        checked=0
        for r in rows(path/"paired.csv"):
            keys=sorted({overlap["groups"][i] for i in ids});index={key:j for j,key in enumerate(keys)}
            counts=np.zeros(len(keys));sums=np.zeros((len(keys),len(METRICS)))
            for i in sorted(ids):
                j=index[overlap["groups"][i]];counts[j]+=1
                sums[j]+=[float(data[i,r["model"]][m])-float(data[i,r["ref"]][m]) for m in METRICS]
            rng=np.random.default_rng(761113);draw=rng.integers(len(keys),size=(6000,len(keys)))
            boot=sums[draw].sum(1)/counts[draw].sum(1)[:,None]
            ci=np.quantile(boot,[.025,.975],axis=0);point=sums.sum(0)/counts.sum()
            for j,m in enumerate(METRICS):
                check(np.allclose(np.array([float(r[m]),float(r[m+"_lo"]),float(r[m+"_hi"])]),[point[j],*ci[:,j]],atol=1e-8,rtol=0),"external paired mismatch")
            checked+=1
        print(folder,len(ids),len(arms),len(data),checked)

def main():
    q=json.loads((ROOT/"config/roster.json").read_text())
    idset=lambda k:{r["id"] for r in q[k]}
    excluded=set(json.loads((ROOT/"config/sensitivity.json").read_text())["excluded"])
    run("development_grid",idset("dev"),{"baseline",*CANDIDATES,*(c+"_direct" for c in CANDIDATES)})
    for s,ids in [("confirmation",idset("confirm")),("CAMO",idset("camo_formal")),("CAMO_sensitivity",idset("camo_formal")-excluded)]:run(s,ids,CONTROLS)
    all_rows=rows(ROOT/"results/CAMO/per_target.csv");clean=rows(ROOT/"results/CAMO_sensitivity/per_target.csv")
    source={(r["id"],r["model"]):r for r in all_rows if r["id"] not in excluded}
    check(all(r==source[r["id"],r["model"]] for r in clean),"sensitivity values differ from primary")
    official=rows(ROOT/"results/official_all_metrics.csv")
    check(len(official)==8 and len({(r["model"],r["set"]) for r in official})==8,"paper metrics table coverage")
    for r in official:
        check(r["model"] in ["A","B","AB","baseline"] and r["set"] in ["CAMO","CAMO_source_clean"],"unknown paper arm")
        check(int(r["n"])==len(idset("camo_formal"))-(len(excluded) if r["set"]=="CAMO_source_clean" else 0),"invalid official source count")
    external()
    print("Checked official primary/sensitivity score coverage and the sensitivity derivation.")
if __name__=="__main__":main()
