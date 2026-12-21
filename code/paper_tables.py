"""Rebuild the numeric results in Tables 3-6 from archived per-image records."""
import argparse
import csv
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
ARMS = ("baseline", "A", "B", "AB")
N = {"confirmation": 120, "CAMO": 250, "CAMO_sensitivity": 238,
     "CHAMELEON": 76, "CHAMELEON_sensitivity": 20}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def scores(dataset):
    data = read(BASE / "results" / dataset / "per_target.csv")
    rows = {(r["id"], r["model"]): r for r in data}
    ids = sorted(i for i, arm in rows if arm == "baseline")
    if len(ids) != N[dataset] or len(rows) != len(data):
        raise ValueError(f"Check IDs and duplicates for {dataset}")
    arms = sorted({arm for _, arm in rows})
    if len(rows) != len(arms) * len(ids):
        raise ValueError(f"Incomplete results for {dataset}")
    values = {arm: np.array([[float(rows[i, arm][k]) for k in ("wF", "S", "MAE")]
                            for i in ids], dtype=float) for arm in arms}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError(f"Non-finite measurements for {dataset}")
    return values


def compare(groups, dataset, first, second):
    d = groups[dataset][first][:, 0] - groups[dataset][second][:, 0]
    rng = np.random.default_rng(761113)
    boot = np.concatenate([
        d[rng.integers(0, len(d), size=(min(128, 6000 - start), len(d)))].mean(axis=1)
        for start in range(0, 6000, 128)
    ])
    values = 100 * np.r_[d.mean(), np.quantile(boot, (0.025, 0.975))]
    return [f"{v:+.3f}" for v in values]


def calculate():
    g = {name: scores(name) for name in N}
    t3 = [["model", *[f"{name}_{m}" for name in ("CAMO", "CHAMELEON")
                     for m in ("wF", "S", "MAE")]]]
    for arm in ARMS:
        t3.append([arm, *[f"{x:.4f}" for name in ("CAMO", "CHAMELEON")
                          for x in g[name][arm].mean(axis=0)]])
    t4 = [["set", "n", "baseline_wF", "AB_wF", "delta_pp", "lo95_pp", "hi95_pp"]]
    for name, number in N.items():
        t4.append([name, str(number), f"{g[name]['baseline'][:,0].mean():.4f}",
                   f"{g[name]['AB'][:,0].mean():.4f}", *compare(g, name, "AB", "baseline")])
    t5 = [["model", "reference", *[f"{name}_{m}_pp" for name in ("confirmation", "CAMO")
                                   for m in ("delta", "lo95", "hi95")]]]
    for a, b in [("crop", "baseline"), ("AB", "crop"), ("AB", "AB_fixedhist"),
                 ("AB", "AB_entropy"), ("AB", "AB_Bconfidence"), ("AB", "AB_Bagree")]:
        t5.append([a, b, *compare(g, "confirmation", a, b), *compare(g, "CAMO", a, b)])
    logs = read(BASE.parent / "results" / "timing_per_image.csv")
    t6 = [["model", "median_ms", "q25_ms", "q75_ms", "peak_MiB"]]
    for arm in ARMS:
        rows = [r for r in logs if r["mode"] == arm]
        if len(rows) != 20 or len({r["id"] for r in rows}) != 20:
            raise ValueError("Expected 20 distinct timing records")
        q = np.percentile([float(r["ms"]) for r in rows], [50, 25, 75])
        peak = max(float(r["peak_mib"]) for r in rows)
        t6.append([arm, *[f"{x:.2f}" for x in (*q, peak)]])
    return {f"table_{i}.csv": t for i, t in enumerate((t3, t4, t5, t6), 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write separate tables in a new directory.")
    args = parser.parse_args()
    tables = calculate()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for filename, rows in tables.items():
        if args.out:
            with (args.out / filename).open("x", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(rows)
            print("Wrote", filename)
        else:
            path = BASE.parent / "results" / "tables" / filename
            with path.open(encoding="utf-8-sig", newline="") as f:
                if rows != list(csv.reader(f)):
                    raise ValueError(f"Recalculated values differ in {filename}")
            print("Verified", filename, len(rows) - 1, "rows")


if __name__ == "__main__":
    main()
