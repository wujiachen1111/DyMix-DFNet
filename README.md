# DyMix-DFNet

Source code for **DyMix-DFNet: Adaptive Receptive Field Modeling and Detail-Preserving Feature Fusion for Lightweight Power Inspection Defect Detection**.

DyMix-DFNet is built on Ultralytics YOLO11n and adds adaptive directional spatial mixing in the backbone and detail-preserving multi-scale feature fusion in the neck.

## Module Mapping

The paper names and code symbols use the following mapping:

| Paper name | Code symbol |
| --- | --- |
| Dy_Mix_CSP | `C3k2_EDMS` |
| Dy_Mix_Structure / DyMixConv | `DynamicMixerStructure`, `DynamicMixer`, `DynamicMixDWConv2d` |
| MS_Feature | `C3k2_MSEARM`, `MSEARM` |
| FeatureEnhancer | `EdgeAwareRefinementModule` |

## Installation

```bash
git clone https://github.com/wujiachen1111/DyMix-DFNet.git
cd DyMix-DFNet
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This repository vendors the modified `ultralytics` source tree. Run commands from the repository root so Python imports the local package.

## Dataset

The power inspection dataset used in the paper is not distributed in this repository. Prepare a YOLO-format dataset and update `datasets/power_inspection/data.yaml`.

Expected layout:

```text
datasets/power_inspection/
  data.yaml
  train/
    images/
    labels/
  val/
    images/
    labels/
```

See `docs/DATASET.md` for class names, split statistics, and release policy.

## Train

```bash
python - <<'PY'
from ultralytics import YOLO

model = YOLO("configs/dymix-dfnet.yaml")
model.train(
    data="datasets/power_inspection/data.yaml",
    epochs=200,
    batch=32,
    imgsz=640,
    optimizer="SGD",
    lr0=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    pretrained=False,
    project="runs/train",
    name="dymix-dfnet",
)
PY
```

## Validate

```bash
python - <<'PY'
from ultralytics import YOLO

model = YOLO("runs/train/dymix-dfnet/weights/best.pt")
model.val(data="datasets/power_inspection/data.yaml", imgsz=640)
PY
```

## Predict

```bash
python - <<'PY'
from ultralytics import YOLO

model = YOLO("runs/train/dymix-dfnet/weights/best.pt")
model.predict(source="path/to/images", imgsz=640, save=True)
PY
```

## Same-Level Benchmark

Dry run without importing Ultralytics or writing run outputs:

```bash
python tools/run_benchmark.py \
  --data datasets/power_inspection/data.yaml \
  --models yolov8n yolov9t yolov10n yolo11n ours \
  --seeds 0 1 2 \
  --dry-run
```

Train the comparison models:

```bash
python tools/run_benchmark.py \
  --data datasets/power_inspection/data.yaml \
  --models yolov8n yolov9t yolov10n yolo11n ours \
  --seeds 0 1 2 \
  --project runs/same_level \
  --device 0
```

Collect metrics:

```bash
python tools/collect_results.py \
  --project runs/same_level \
  --output runs/same_level/summary.csv
```

## Quick Build Check

```bash
python -c "from ultralytics import YOLO; YOLO('configs/dymix-dfnet.yaml')"
```

## License

This repository is released under the GNU Affero General Public License v3.0. The code is based on Ultralytics YOLO and keeps the upstream AGPL-3.0 license notices. See `LICENSE` and `NOTICE`.
