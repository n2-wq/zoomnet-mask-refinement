"""Read-only checks for ZoomNet pilot and formal results. Paths are relative to the experiment root."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import numpy as np

METRICS = ("S", "wF", "MAE")
CANDIDATES = [f"{prefix}{index:02d}" for prefix in ("G", "L") for index in range(1, 11)]
HEX = re.compile(r"[0-9a-f]{64}")

def check(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

def resolve(root, relative):
    path = (root / relative).resolve()
    check(path.is_relative_to(root), f"path outside experiment: {relative}")
    return path

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))

def read_roster(root, name):
    data = json.loads(resolve(root, name).read_text())
    return data.get("splits", data)

def census(root, args):
    sets = read_roster(root, args.roster)
    digest = sha(resolve(root, args.roster))
    if args.roster_sha:
        check(digest == args.roster_sha, "unexpected roster checksum")
    ids = {}; raw = {}; rgb = {}; details = {}
    for split, items in sets.items():
        check(isinstance(items, list) and items, f"invalid split {split}")
        counts = Counter()
        for item in items:
            key = item["id"]; name = f"{split}/{key}"
            path = resolve(root, item["rgb"]); target = resolve(root, item["gt"])
            check(sha(path) == item["rgb_sha"], f"RGB hash mismatch: {name}")
            check(sha(target) == item["gt_sha"], f"GT hash mismatch: {name}")
            with Image.open(path) as im:
                a = np.array(im.convert("RGB"))
            with Image.open(target) as im:
                y = np.array(im.convert("L"))
            check(a.shape[:2] == y.shape, f"shape mismatch: {name}")
            pixel_hash = hashlib.sha256(np.asarray(a.shape, dtype="<i8").tobytes() + a.tobytes()).hexdigest()
            for registry, value in [(ids,key), (raw,item["rgb_sha"]), (rgb,pixel_hash)]:
                check(value not in registry, f"duplicate original: {name} and {registry.get(value)}")
                registry[value] = name
            counts["images"] += 1
            counts["images_nonbinary_gt"] += int(np.any((y != 0) & (y != 255)))
            counts["empty_gt_above_128"] += int(not np.any(y > 128))
        details[split] = dict(counts)
    return dict(roster=args.roster, sha256=digest, unique_originals=len(rgb), by_split=details)

def metrics_table(path):
    data = {}
    for row in rows(path):
        key = row["id"],row["model"]
        check(key not in data, f"duplicate row {key}")
        values = np.array([float(row[name]) for name in METRICS])
        check(np.isfinite(values).all() and np.all((values>=0)&(values<=1+1e-8)), f"invalid metric {key}")
        data[key] = values
    check(data, "empty scores")
    return data

def grid(root,args):
    q = read_roster(root,args.roster); items = q[args.split]
    ids = [item["id"] for item in items]; check(len(ids)==len(set(ids)), "duplicate roster ID")
    names = args.models or ["baseline", *CANDIDATES, *(x+"_direct" for x in CANDIDATES)]
    check(len(names)==len(set(names)), "duplicate arm name")
    if args.coefficients:
        coefficients = json.loads(resolve(root,args.coefficients).read_text())
        check(set(coefficients)==set(names)-{"baseline"}, "coefficient set incomplete or contains unexpected arm")
        for k,v in coefficients.items():
            check(v["scale"] in (.25,.5,.75,1.) and len(v["cost"])==4 and np.isfinite(v["cost"]).all(), f"malformed fit result {k}")
    table = metrics_table(resolve(root,args.per_target))
    expected = {(i,n) for i in ids for n in names}
    missing = sorted(expected-set(table));extra = sorted(set(table)-expected)
    check(not missing and not extra, f"grid mismatch: missing {missing[:3]}, extra {extra[:3]}")
    summary_items = rows(resolve(root,args.summary))
    summary = {r["model"]:r for r in summary_items}
    check(len(summary)==len(summary_items) and set(summary)==set(names), "invalid summary model roster")
    for name,row in summary.items():
        check(int(row["n"])==len(ids), f"wrong summary N for {name}")
        actual = np.mean([table[i,name] for i in ids],axis=0)
        stated = np.array([float(row[k]) for k in METRICS])
        check(np.allclose(actual,stated,atol=1e-9,rtol=0), f"incorrect summary {name}")
    return dict(roster=args.roster, split=args.split, originals=len(ids), arms=len(names), rows=len(table),
                scores_sha256=sha(resolve(root,args.per_target)), summary_sha256=sha(resolve(root,args.summary)))

def paired(root,args):
    source = resolve(root,args.per_target);table=metrics_table(source)
    if args.groups:
        raw=json.loads(resolve(root,args.groups).read_text())
        check(isinstance(raw,dict) and all(isinstance(v,str) for v in raw.values()), "groups must map target IDs to original IDs")
        group_to = lambda i:raw[i]
    else:
        group_to = lambda i:i
    stats=rows(resolve(root,args.stats));seen=set();records=[]
    expected_pairs={tuple(t.split('=')) for t in (args.expect_pair or [])}
    check(all(len(x)==2 for x in expected_pairs), "expected pair syntax is MODEL=REFERENCE")
    for report in stats:
        left,right=report["model"],report["reference"]; token=(left,right)
        check(token not in seen, f"duplicate paired statistic {token}")
        seen.add(token)
        left_ids={i for i,n in table if n==left};right_ids={i for i,n in table if n==right}
        check(left_ids==right_ids and left_ids, f"unpaired arms {token}")
        bag=defaultdict(list)
        for i in sorted(left_ids):
            bag[group_to(i)].append(table[i,left]-table[i,right])
        d=np.stack([np.mean(bag[k],axis=0) for k in sorted(bag)])
        check(int(report["originals"])==len(d),f"reported N differs for {token}")
        # Every pair receives identical random draws; preserve incoming metric sign, including MAE.
        rng=np.random.default_rng(args.seed)
        draws=[]
        for start in range(0,args.draws,256):
            ix=rng.integers(0,len(d),(min(256,args.draws-start),len(d)))
            draws.append(d[ix].mean(axis=1))
        ci=np.quantile(np.concatenate(draws),[.025,.975],axis=0);point=d.mean(axis=0)
        for k,m in enumerate(METRICS):
            actual=[point[k],ci[0,k],ci[1,k]]
            stated=[float(report[m]),float(report[m+"_lo"]),float(report[m+"_hi"])]
            check(np.allclose(actual,stated,atol=args.tolerance,rtol=0), f"paired estimate differs for {token}, {m}")
        records.append(dict(model=left,reference=right,originals=len(d)))
    check(bool(seen) and expected_pairs<=seen, "required paired contrasts missing")
    return dict(contrasts=len(records), samples=args.draws, seed=args.seed, group_map=args.groups,
                comparison_unit="equal-weight original, then equal-weight repeated targets within original" if args.groups else "target ID (must be one original per ID)",
                source_sha256=sha(source), stats_sha256=sha(resolve(root,args.stats)))

def frozen(root,args):
    file=resolve(root,args.manifest);report=json.loads(file.read_text())
    maps=report.get(args.key,report)
    check(isinstance(maps,dict) and maps,"missing checksum mapping")
    for name,value in maps.items():
        check(isinstance(value,str) and bool(HEX.fullmatch(value)), f"invalid SHA-256 entry {name}")
        check(sha(resolve(root,name))==value, f"changed frozen artifact {name}")
    if args.manifest_sha:
        check(sha(file)==args.manifest_sha,"freeze manifest changed")
    return dict(manifest=str(file.relative_to(root)),sha256=sha(file),verified_files=len(maps))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    sub=cli.add_subparsers(dest="action",required=True)
    p=sub.add_parser("roster");p.add_argument("--roster",required=True);p.add_argument("--roster-sha")
    p=sub.add_parser("grid");p.add_argument("--roster",required=True);p.add_argument("--split",required=True);p.add_argument("--per-target",required=True);p.add_argument("--summary",required=True);p.add_argument("--models",nargs="+");p.add_argument("--coefficients")
    p=sub.add_parser("paired");p.add_argument("--per-target",required=True);p.add_argument("--stats",required=True);p.add_argument("--groups");p.add_argument("--expect-pair",action="append");p.add_argument("--draws",type=int,default=6000);p.add_argument("--seed",type=int,default=761113);p.add_argument("--tolerance",type=float,default=1e-8)
    p=sub.add_parser("frozen");p.add_argument("--manifest",required=True);p.add_argument("--key",default="files");p.add_argument("--manifest-sha")
    args=cli.parse_args()
    if hasattr(args,"draws"):check(args.draws>=2,"too few draws")
    ans={"roster":census,"grid":grid,"paired":paired,"frozen":frozen}[args.action](args.root.resolve(),args)
    print(json.dumps(ans,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
