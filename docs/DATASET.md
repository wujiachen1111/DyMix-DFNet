# Dataset

The full power inspection dataset used in the paper is not included in this repository. The code release provides only the dataset schema and a `data.yaml` template so reviewers and users can reproduce the pipeline with an authorized local copy.

## Format

Use standard YOLO detection format:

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

Each label file must use normalized YOLO boxes:

```text
class_id x_center y_center width height
```

## Classes

| ID | Class |
| --- | --- |
| 0 | `insulator` |
| 1 | `insulator_stringdroptest` |
| 2 | `insulator_breakage` |
| 3 | `insulator_flashover` |
| 4 | `damper` |
| 5 | `damper_corrode` |
| 6 | `damper_breakage` |
| 7 | `nest` |

## Paper Statistics

The paper reports 4,202 high-resolution images and 16,542 annotated instances. The split contains 3,361 training images and 841 validation/test images, divided by geographic locations and inspection sequences.

| Class | Train instances | Test instances | Total instances |
| --- | ---: | ---: | ---: |
| Insulator | 4,747 | 1,140 | 5,887 |
| Insulator String Dropout | 1,247 | 305 | 1,552 |
| Insulator Breakage | 1,080 | 295 | 1,375 |
| Insulator Flashover | 2,109 | 497 | 2,606 |
| Damper | 1,680 | 400 | 2,080 |
| Damper Corrosion | 1,370 | 282 | 1,652 |
| Damper Breakage | 586 | 141 | 727 |
| Nest | 541 | 122 | 663 |

## Release Policy

The complete dataset and trained weights are intentionally excluded from this source-code release. If the dataset is released later, publish it separately and keep this repository's `data.yaml` paths unchanged or document the replacement paths.
