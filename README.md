# cv-toolkit

A small Python library for everyday computer vision work: image operations, visualisation, and evaluation metrics for classification and object detection. The package is imported as `cvcore`.

I use its detection evaluator in my [road damage detection project](https://github.com/gracyy-rm/Road_damage_object_detection) to compare YOLOv8 and RT-DETR models.

## What it includes

| Module | Functions and classes |
|---|---|
| Input and colour | `load_image`, `save_image`, `image_info`, `image_statistics`, `convert_color` |
| Geometry | `crop`, `resize`, `rotate`, `flip`, `translate`, `pad` |
| Enhancement | `blur`, `roi_blur`, `detect_edge`, `blend` |
| Plotting | `image_row`, `image_grid`, `bbox`, `segment` |
| Detection metrics | `ImageEvaluator`, `DatasetEvaluator` |
| Classification metrics | Per-image evaluation for binary, multiclass and multilabel tasks |

## Installation

```bash
git clone https://github.com/gracyy-rm/cv-toolkit.git
cd cv-toolkit
pip install -e .
```

The metric modules need a few extra packages:

```bash
pip install pandas pillow tabulate
```

## Image operations

```python
from cvcore import load_image, resize, blur, detect_edge, image_row

image = load_image("photo.jpg")
small = resize(image, (640, 640))
smooth = blur(small, kernel_size=5)
edges = detect_edge(smooth, method="sobel")

image_row(original=small, edges=edges)
```

## Detection evaluation

`DatasetEvaluator` matches predictions to ground truth using either IoU (Intersection over Union) or IoS (Intersection over Smaller area).

```python
from cvcore.metric_operations.detection import DatasetEvaluator

evaluator = DatasetEvaluator("data/gt", "data/pred", threshold=0.5, metric_type="ios")
evaluator.get_stat(confidence_thresholds=[0.1, 0.2, 0.3, 0.4, 0.5])

print(evaluator.results["map_50"])
print(evaluator.results["map_50_95"])
```

It reports:

- True positives, false positives and false negatives
- Precision, recall and F1 at each confidence threshold, overall and per class
- Average precision per class, mAP50 and mAP50-95

You can also filter images by a per-class metric to inspect failure cases.

### Input format

Each image has one ground truth file and one prediction file with the same name. Boxes are `[x1, y1, x2, y2]`.

Ground truth (`data/gt/img_001.json`):

```json
{
  "image_id": "img_001",
  "image_path": "images/img_001.jpg",
  "annotations": [
    {"class_id": 0, "label": "pothole", "bbox": [34, 50, 120, 140]}
  ]
}
```

Prediction (`data/pred/img_001.json`):

```json
{
  "image_id": "img_001",
  "predictions": [
    {"class_id": 0, "label": "pothole", "confidence": 0.87, "bbox": [36, 48, 118, 138]}
  ]
}
```

## Examples

The notebooks in [`notebook/`](./notebook/) show the image operations, plotting and metric modules, with sample data in [`assets/`](./assets/).
