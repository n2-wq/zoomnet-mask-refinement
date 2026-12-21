"""从四组原始概率 PNG 和公开真值重算 ZoomNet 的 PR 与 Fβ 曲线。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
MODELS = ("baseline", "A", "B", "AB")

def read_mask(path, expected_sha=None):
    data = path.read_bytes()
    if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"标注文件与登记的 SHA-256 不一致：{path}")
    result = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if result is None:
        raise ValueError(f"无法解码：{path}")
    return result

def one_image(prediction, truth):
    if prediction.shape != truth.shape:
        raise ValueError(f"预测与标注尺寸不符：{prediction.shape}, {truth.shape}")
    # 对齐作者使用的 PySODMetrics 1.2.4。常数预测保留原概率。
    prob = prediction / 255.0
    lo, hi = prob.min(), prob.max()
    if lo != hi:
        prob = (prob - lo) / (hi - lo)
    level = (prob * 255).astype(np.uint8)
    fg = truth > 128
    pos = np.bincount(level[fg], minlength=256)
    neg = np.bincount(level[~fg], minlength=256)
    tp = np.cumsum(pos[::-1])[::-1]
    fp = np.cumsum(neg[::-1])[::-1]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(fg.sum()), 1)
    numerator = 1.3 * precision * recall
    fbeta = numerator / np.where(numerator == 0, 1, .3 * precision + recall)
    return np.stack([precision, recall, fbeta])

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def calculate(data_root, pred_root):
    config = PACKAGE / "code" / "config"
    datasets = [
        ("CAMO", load_json(config / "roster.json")["camo_formal"],
         set(load_json(config / "sensitivity.json")["excluded"])),
        ("CHAMELEON", load_json(config / "chameleon_roster.json")["chameleon"],
         set(load_json(config / "chameleon_sensitivity.json")["excluded"])),
    ]
    for name, roster, excluded in datasets:
        sums = np.zeros((2, len(MODELS), 3, 256))
        counts = [0, 0]
        for row in sorted(roster, key=lambda r: r["id"]):
            gt = read_mask(data_root / row["gt"], row["gt_sha"])
            keep = row["id"] not in excluded
            counts[0] += 1
            counts[1] += int(keep)
            for j, model in enumerate(MODELS):
                path = pred_root / name / model / (row["id"] + ".png")
                curve = one_image(read_mask(path), gt)
                sums[0, j] += curve
                if keep:
                    sums[1, j] += curve
        for k, dataset in enumerate([name, name + "_source_clean"]):
            for j, model in enumerate(MODELS):
                mean = sums[k, j] / counts[k]
                for t in range(256):
                    yield (dataset, counts[k], model, t, *mean[:, t])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="含 Dataset/TestDataset/ 的资源目录")
    parser.add_argument("--pred-root", type=Path, default=PACKAGE / "predictions")
    parser.add_argument("--out", type=Path, required=True, help="新的 CSV 文件路径")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("输出文件已存在，请指定新文件名")
    rows = list(calculate(args.data_root, args.pred_root))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset","n","model","threshold","precision","recall","Fbeta"])
        writer.writerows(rows)
    print(f"已写出 {len(rows)} 个 阈值/模型/数据集 组合：{args.out}")

if __name__ == "__main__":
    main()
