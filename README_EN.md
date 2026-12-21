# ZoomNet camouflaged object mask refinement

This repository contains the code, frozen configurations, per-image results, tables, curve data, and prediction maps for the paper **"Refining camouflaged object masks using scale disagreement and directional weighting of two crop predictions."** The original ResNet-50 ZoomNet checkpoint and the raw image datasets are not redistributed here; see [Sources](#sources). A Chinese overview is in [README.md](README.md).

The model uses the original ResNet-50 ZoomNet checkpoint together with the feature and crop operations in [features.py](code/features.py) and the fixed rules in [frozen.py](code/frozen.py). No additional network weights are required. The four prediction directories match the rows of Table 3.

| Directory | Configuration | Coefficient |
|---|---|---:|
| baseline | Original ZoomNet | — |
| A | Image-specific clipping | 0.50 |
| B | Directional weighting | 0.50 |
| AB | Clipping followed by directional weighting | 0.75 |

## Repository contents

| Content | Location |
|---|---|
| Code, frozen configurations, image manifests | [code/](code/) — see [code/README.md](code/README.md) |
| Per-image results and paired intervals | [code/results/](code/results/) |
| Reconstructed Tables 3–6 | [results/tables/](results/tables/) and [results/timing_per_image.csv](results/timing_per_image.csv) |
| Extended results workbook | [results/Experiments.xlsx](results/Experiments.xlsx) |
| Threshold curves | [results/curves/](results/curves/) |
| Additional exploratory results | [results/exploratory/](results/exploratory/) |
| Prediction maps (CAMO 250 images, CHAMELEON 76 images × 4 configurations) | [predictions/](predictions/) |
| Synthetic smoke-test image | [demo/smoke_input.png](demo/smoke_input.png) |

## Inference

The checkpoint is not included in this repository. Download it from the original v0.0.1 release with the bundled script:

```bash
python code/download.py --data-root weights --weights
```

This writes `weights/cod_zoomnet_r50_bs8_e40_2022-03-04.pth` and checks it against the published SHA-256. You can also download the checkpoint from the original release page and pass `--weights` with its path.

CPU smoke test (Python 3.13):

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
python predict.py --input demo/smoke_input.png --out run_one --device cpu
```

`demo/smoke_input.png` is a synthetic image used only to check that the inference path runs. The combined prediction is `run_one/AB/smoke_input.png`. Replace the input with any local RGB photograph or a folder of photographs. Each output is an 8-bit grayscale foreground probability map at the input resolution. Choose a fresh destination outside the input folder. Results can differ slightly across devices.

## Archived results

```bash
python check_files.py
python code/verify_results.py
python code/paper_tables.py
```

Run the file check before editing any repository files. The other commands verify per-image results and reconstruct Tables 3–6 from archived scores and timings. Differences in weighted F are in percentage points. Whole images are resampled with replacement 6,000 times using seed 761113. The timing table summarizes the original 20-image RTX 4090 records in [timing_per_image.csv](results/timing_per_image.csv). The four-output example shares intermediate features and has a different runtime.

## Full evaluation

The complete datasets are external. The repository contains the prediction maps for the 250 CAMO and 76 CHAMELEON images, fixed file lists, and archived results. We use mask dimensions for evaluation when they differ from image dimensions. Keep the main evaluator (PySODMetrics 1.6.2) separate from the original baseline evaluator (1.2.4). Use a separate Linux GPU environment with Python 3.12 and the versions in [versions.json](code/versions.json). The following commands assume the repository layout and a new output directory.

```bash
cd code
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python download.py --data-root ../weights --weights
DATA=../resources
CKPT=../weights/cod_zoomnet_r50_bs8_e40_2022-03-04.pth
python download.py --data-root "$DATA" --split camo_formal chameleon
python experiment.py --weights "$CKPT" --data-root "$DATA" --split camo_formal --mode controls --out ../run_camo --write-primary-maps --exclude config/sensitivity.json
python experiment.py --weights "$CKPT" --data-root "$DATA" --roster config/chameleon_roster.json --split chameleon --mode primary --out ../run_chameleon --write-primary-maps --exclude config/chameleon_sensitivity.json
python ../results/curves/recompute.py --data-root "$DATA" --out ../curves_recomputed.csv
```

The last command uses the bundled maps in `predictions` and the downloaded ground truth. The optional `--pred-root` argument accepts a directory with the same dataset and method subdirectories. See [the experiment instructions](code/README.md) for coefficient fitting, development, confirmation, and baseline reproduction. Archived measurements include the less favorable controls and source-overlap checks.

## Sources

Pang et al., [Zoom In and Out](https://doi.org/10.1109/CVPR52688.2022.00220), CVPR 2022. The relevant [source files](https://github.com/lartpang/ZoomNet/tree/d21a3fc2d89db9cac7e87f4a3011768905c58e8d) retain their [MIT license](code/vendor/ZoomNet/LICENSE). The original [v0.0.1 checkpoint](https://github.com/lartpang/ZoomNet/releases/tag/v0.0.1) has SHA-256 `855cfe9fedc5bd64cdf75863f835b76d0cac53ec96cc14ed5522b4ee90cccb58`. Image and mask manifests refer to this [fixed data snapshot](https://huggingface.co/datasets/cod-tdq/cod/tree/c4e97371fa835cd0a778ba67c071f24ca5deaf11). The checkpoint and the raw images/annotations are not redistributed here; check the applicable terms for third-party materials before reuse.
