"""使用已冻结的 ZoomNet 方法处理本地单图或目录，支持 Windows 中文路径。"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
import infer


def read_rgb(path):
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"无法读取图片 {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="单张图片或图片目录")
    parser.add_argument("--out", type=Path, required=True, help="输出目录")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "cod_zoomnet_r50_bs8_e40_2022-03-04.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mode", choices=["primary", "controls", "candidates", "directional"], default="primary")
    args = parser.parse_args()

    items = infer.images(args.input, args.out)
    infer.configure()
    model = infer.load_model(args.weights, args.device)
    config = infer.load_config()
    for index, (path, relative_name) in enumerate(items, start=1):
        rgb = read_rgb(path)
        bank = infer.unpack(infer.extract_bank(model, rgb, include_outer=args.mode == "candidates"))
        for arm, probability in infer.render(bank, args.mode, config):
            mask = infer.native_png(probability, rgb.shape[:2][::-1])
            infer.write_png(args.out / arm / relative_name, mask)
        print(f"{index}/{len(items)} {relative_name}", flush=True)


if __name__ == "__main__":
    main()
