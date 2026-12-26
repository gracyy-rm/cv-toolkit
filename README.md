# cvcore

**Evaluate computer vision models and see where they fail.**

![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)

`cvcore` is a Python toolkit for classification, object detection and instance segmentation. It reads your ground truth and predictions from JSON files, computes the metrics, and shows you the images behind the numbers. It also includes everyday image operations and plotting helpers.

I use its detection evaluator in my [road damage detection project](https://github.com/gracyy-rm/Road_damage_object_detection) to compare YOLOv8 and RT-DETR models.

## Contents

- [Why cvcore](#why-cvcore)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Classification](#classification)
- [Object detection](#object-detection)
- [Segmentation](#segmentation)
- [Image operations](#image-operations)
- [Visualization](#visualization)
- [Data formats](#data-formats)
- [API overview](#api-overview)
- [Notebooks](#notebooks)
- [Project layout](#project-layout)
- [License](#license)

## Why cvcore

A single score tells you how good a model is, but not what to fix. `cvcore` helps with both.

| You want to | cvcore gives you |
| --- | --- |
| Measure a model | Precision, recall, F1, accuracy, AP, mAP@0.5, mAP@0.5:0.95, IoU, Dice, and boundary precision, recall and F1 |
| Choose a confidence threshold | Metrics reported across a range of thresholds |
| Find weak classes | Per-class breakdowns |
| Inspect failures | Filtering by metric, and side-by-side ground truth and prediction plots |
| Find the hardest images | `worst()` and `plot_worst()` for segmentation |
| Compare conditions | `group_stat()` to group segmentation results by attributes such as weather |

## Installation

Requires Python 3.9 or newer.

```bash
pip install git+https://github.com/gracyy-rm/cv-toolkit.git
```

To work on the source or run the examples with the sample data:

```bash
git clone https://github.com/gracyy-rm/cv-toolkit.git
cd cv-toolkit
pip install -e .
```

## Quick start

> The sample JSON files store image paths relative to a folder one level below the project root. Run the examples from `notebook/` or any folder at that depth.

```python
from cvcore.metric_operations.detection import DatasetEvaluator

evaluator = DatasetEvaluator("../assets/detection/gt", "../assets/detection/pred")
evaluator.get_stat()    # prints overall, per-class and AP tables

print(f"mAP@0.5:      {evaluator.map_50:.4f}")
print(f"mAP@0.5:0.95: {evaluator.map_50_95:.4f}")
```

```text
mAP@0.5:      0.8667
mAP@0.5:0.95: 0.4600
```

## Classification

Supports **binary**, **multiclass** and **multilabel** problems, for a single image or a whole folder.

```python
from cvcore.metric_operations.classification import Dataset

dataset = Dataset(
    "../assets/binary/gt",
    "../assets/binary/pred",
    unique_classes=["Not Vehicle", "Vehicle"],    # binary: [negative, positive]
    classification_type="binary",                 # "binary", "multiclass" or "multilabel"
)
dataset.get_stat()
dataset.plot(num_samples=4, seed=0)
```

Image-level result on the sample data:

| TP | FP | FN | TN | Precision | Recall | F1 | Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 1 | 1 | 8 | 0.8333 | 0.8333 | 0.8333 | 0.8667 |

<img src="assets/readme/classification.jpg" alt="Four sample images with their ground truth and predicted labels" width="600">

To look at only the mistakes:

```python
mistakes = dataset.filter(accuracy_eq=0)
mistakes.plot(num_samples=2, seed=0)
```

## Object detection

Predictions are matched to ground truth using **IoU** (intersection over union) or **IoS** (intersection over the smaller area).

Evaluate one image:

```python
from cvcore.metric_operations.detection import ImageEvaluator

single = ImageEvaluator(
    "../assets/detection/gt/China_Drone_000040.json",
    "../assets/detection/pred/China_Drone_000040.json",
)
single.get_stat()
single.plot(confidence_threshold=0.3, show_stats=True)
```

Evaluate a folder and pull out the images where the model misses objects:

```python
from cvcore.metric_operations.detection import DatasetEvaluator

dataset = DatasetEvaluator("../assets/detection/gt", "../assets/detection/pred", threshold=0.5)
dataset.get_stat()

missed = dataset.filter(
    class_names=None,                  # all classes
    model_confidence_threshold=0.3,    # ignore predictions below this score
    metric="recall",
    eq="<",
    class_confidence_threshold=1,      # keep images with recall below 1
)
missed.plot(num_samples=2, confidence_threshold=0.3)
```

Sample data results (IoU 0.5):

| Class | AP@0.5 |
| --- | ---: |
| Longitudinal crack | 1.0000 |
| Transverse crack | 0.6000 |
| Alligator crack | 1.0000 |
| **mAP@0.5** | **0.8667** |
| **mAP@0.5:0.95** | **0.4600** |

A class with no ground-truth objects has no AP and is left out of the mean.

## Segmentation

Instance-level matching (IoU, Dice or IoS) with AP and mAP, plus pixel-level metrics. Boundary precision, recall and F1 score how well the edges line up, within a tolerance in pixels. Masks can be polygons or image files.

![Segmentation results: ground truth, predictions and an error map of true positives, false positives and false negatives](assets/readme/segmentation.jpg)

```python
from cvcore.metric_operations.segmentation import SegDatasetEvaluator

evaluator = SegDatasetEvaluator("../assets/segmentation/gt", "../assets/segmentation/pred")
evaluator.get_stat()

print(evaluator.worst(n=3))                  # images with the lowest IoU
print(evaluator.worst(n=3, metric="boundary_f1"))    # images with the poorest edges
print(evaluator.group_stat(by="weather"))    # IoU grouped by a ground-truth attribute

evaluator.plot_worst(n=2, confidence_threshold=0.25)
```

Sample data results:

| mAP@0.5 | mAP@0.5:0.95 | Pooled pixel IoU | Pooled pixel Dice | Boundary F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.8558 | 0.5535 | 0.8749 | 0.9333 | 0.6016 |

Pixel and boundary values are at confidence 0.25. The boundary tolerance is the default, 0.8% of the image diagonal (6 px here).

## Image operations

Load, save, convert, crop, resize, rotate, flip, translate, pad, blur, detect edges and blend. Images are NumPy arrays in RGB order.

![A photo shown as the original, rotated, blurred and as Canny edges](assets/readme/image_operations.jpg)

```python
from cvcore.image_operations import load_image, save_image, resize, rotate, flip, blur, detect_edge

image = load_image("../assets/images/cat.jpg")

small = resize(image, 640)              # longest side = 640, keeps aspect ratio
exact = resize(image, (640, 480))       # exact (width, height)
turned = rotate(small, angle=30)        # counter-clockwise
mirrored = flip(small, type="horizontal")
soft = blur(small, method="gaussian", kernel_size=15)
edges = detect_edge(small, method="canny", threshold1=100, threshold2=200)

save_image("edges.png", edges)
```

## Visualization

```python
import numpy as np
from cvcore.image_operations import load_image
from cvcore.plot_operations import image_row, image_grid, bbox, segment

image = load_image("../assets/images/cat.jpg")
gray = load_image("../assets/images/cat.jpg", mode="grayscale")

image_row(Original=image, Grayscale=gray)
image_grid([image, gray], rows=1, cols=2, titles=["Original", "Grayscale"])

bbox(image, [[500, 800, 2000, 2500]], ["cat"])    # [x, y, width, height]

mask = np.zeros(image.shape[:2], dtype=np.uint8)
mask[800:3300, 500:2500] = 1
segment(image, [mask], ["cat"], bbox_flag=True, segment_type="both")
```

## Data formats

Each image has one ground-truth file and one prediction file with the same name:

```text
data/
├── gt/
│   └── cat.json
└── pred/
    └── cat.json
```

**Classification**

```text
gt/<name>.json     {"image_path": "cat.jpg", "labels": ["Cat"]}
pred/<name>.json   {"predictions": ["Cat"], "confidence_scores": [0.93]}
```

**Object detection**

```text
gt/<name>.json     {"image_id", "image_path",
                    "annotations": [{"class_id", "label", "bbox"}]}
pred/<name>.json   {"image_id",
                    "predictions": [{"class_id", "label", "confidence", "bbox"}]}
```

**Segmentation**

The same layout as detection, with these differences:

- Both files need `image_width` and `image_height`.
- Each instance has `segmentation` (a list of polygons) or `mask_path` instead of `bbox`.
- Ground-truth files may include `attributes`, such as `{"weather": "rainy"}`, for grouping.

**Box formats**

| Used by | Format (pixels) |
| --- | --- |
| Detection JSON files | `[x_min, y_min, x_max, y_max]` |
| `bbox()` plotting helper | `[x, y, width, height]` |

## API overview

| Module | Classes and functions |
| --- | --- |
| `cvcore.metric_operations.classification` | `Image`, `Dataset` |
| `cvcore.metric_operations.detection` | `ImageEvaluator`, `DatasetEvaluator` |
| `cvcore.metric_operations.segmentation` | `SegImageEvaluator`, `SegDatasetEvaluator` |
| `cvcore.image_operations` | `load_image`, `save_image`, `image_info`, `image_statistics`, `convert_color`, `crop`, `resize`, `rotate`, `flip`, `translate`, `pad`, `blur`, `roi_blur`, `detect_edge`, `blend` |
| `cvcore.plot_operations` | `image_row`, `image_grid`, `bbox`, `segment` |

## Notebooks

Step-by-step walkthroughs of each module:

| Notebook | Covers |
| --- | --- |
| [Image operations](notebook/image_operations_module.ipynb) | I/O, geometric operations, enhancement |
| [Classification metrics](notebook/metric_classification.ipynb) | Binary, multiclass, multilabel |
| [Detection metrics](notebook/metric_detection.ipynb) | Box matching, AP, mAP |
| [Segmentation metrics](notebook/metric_segmentation.ipynb) | Instance-level and pixel-level |
| [Visualization](notebook/plot_module.ipynb) | Plotting helpers |

```bash
pip install jupyterlab
jupyter lab notebook/
```

## Project layout

```text
├── pyproject.toml
├── requirements.txt
├── assets/                 # sample images, JSON files and README figures
├── notebook/               # walkthroughs of each module
└── src/cvcore/
    ├── image_operations/   # io.py, geometric.py, enhancement.py
    ├── metric_operations/  # classification.py, detection.py, segmentation.py
    └── plot_operations/    # plot.py
```

## Author

**Gracy Yadav** ([@gracyy-rm](https://github.com/gracyy-rm))

## License

The code is released under the [MIT License](LICENSE). Sample images in `assets/` come from third parties or are derived from them, and may be subject to their own terms.
