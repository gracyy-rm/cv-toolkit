"""Segmentation evaluation, built on top of the detection evaluators.

Same workflow as detection: one GT json and one prediction json per image
(matched by file name), then ``SegImageEvaluator`` for a single image and
``SegDatasetEvaluator`` for a whole folder.

JSON format (pixel coordinates of the original image)::

    gt/<id>.json    {"image_id", "image_path", "image_width", "image_height",
                     "attributes": {"weather": "rainy", ...},          # optional
                     "annotations": [{"class_id", "label",
                                      "segmentation": [[x1, y1, x2, y2, ...], ...]}]}
    pred/<id>.json  {"image_id", "image_width", "image_height",
                     "predictions": [{"class_id", "label", "confidence",
                                      "segmentation": [[x1, y1, x2, y2, ...], ...]}]}

``segmentation`` is one instance = a list of polygons (flat ``[x, y, x, y, ...]`` or
``[[x, y], ...]``). Instead of ``segmentation`` an instance may give ``"mask_path"``
(a PNG, non-zero = object).

Two views of quality are reported:

* **Instance level** (like detection): every GT/predicted instance is matched 1-to-1 by
  mask IoU (or Dice / IoS) -> TP / FP / FN, precision, recall, F1, AP, mAP@0.5, mAP@0.5:0.95.
* **Semantic level** (pixels): all instances of a class are merged into one mask per image
  -> per-image IoU / Dice / precision / recall, plus dataset-pooled values.
  For one-class tasks such as road segmentation this is the "road IoU".
* **Boundary level** (edges, on the same merged class masks): boundary precision, recall and F1,
  i.e. the share of edge pixels lying within ``boundary_tolerance`` pixels of the other mask's edge
  (default: 0.8% of the image diagonal). The image frame does not count as an edge.
"""
from __future__ import annotations

import copy
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tabulate import tabulate

from .detection import DatasetEvaluator, ImageEvaluator, _resolve_class_ids, tqdm

__all__ = ["SegImageEvaluator", "SegDatasetEvaluator", "rasterize_instance"]

_METRICS = ("iou", "dice", "ios")
_BOUNDARY_KEYS = ("boundary_precision", "boundary_recall", "boundary_f1")
_BOUNDARY_COLUMNS = ["Boundary Precision", "Boundary Recall", "Boundary F1"]
_BOUNDARY_COUNTS = ("pred_matched", "pred_boundary_px", "gt_matched", "gt_boundary_px")
_BOUNDARY_TOLERANCE_RATIO = 0.008          # of the image diagonal (DAVIS benchmark value)


# --------------------------------------------------------------------------- masks
def _as_polygons(segmentation):
    """Normalise a ``segmentation`` value into a list of flat float lists (>= 3 points each)."""
    if not segmentation:
        return []
    first = segmentation[0]
    if isinstance(first, (int, float)):                      # one flat polygon
        polys = [segmentation]
    elif all(isinstance(pt, (list, tuple)) and len(pt) == 2 and
             all(isinstance(v, (int, float)) for v in pt) for pt in segmentation):
        polys = [[v for pt in segmentation for v in pt]]     # one polygon as [[x, y], ...]
    else:                                                    # list of polygons
        polys = [[v for pt in p for v in pt] if p and isinstance(p[0], (list, tuple)) else list(p)
                 for p in segmentation]
    return [p for p in polys if len(p) >= 6]



def rasterize_instance(obj, width, height):
    """Boolean ``(height, width)`` mask of one GT/prediction instance."""
    if obj.get("mask_path"):
        img = Image.open(obj["mask_path"]).convert("L")
        if img.size != (width, height):
            img = img.resize((width, height), Image.NEAREST)
        return np.asarray(img) > 0

    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for poly in _as_polygons(obj.get("segmentation")):
        draw.polygon([float(v) for v in poly], fill=1)
    return np.asarray(canvas, dtype=bool)


def _overlap(a, b, area_a, area_b, mode):
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    if mode == "dice":
        denom = area_a + area_b
        return 2.0 * inter / denom if denom else 0.0
    if mode == "ios":
        denom = min(area_a, area_b)
    else:
        denom = area_a + area_b - inter
    return inter / denom if denom else 0.0


def _pixel_metrics(gt, pred):
    """IoU/Dice/precision/recall of two boolean masks. Undefined values are ``None``."""
    inter = int(np.count_nonzero(gt & pred))
    gt_area = int(np.count_nonzero(gt))
    pred_area = int(np.count_nonzero(pred))
    union = gt_area + pred_area - inter
    return {
        "inter": inter, "union": union, "gt_area": gt_area, "pred_area": pred_area,
        "iou": inter / union if union else None,
        "dice": 2 * inter / (gt_area + pred_area) if (gt_area + pred_area) else None,
        "precision": inter / pred_area if pred_area else None,
        "recall": inter / gt_area if gt_area else None,
    }


# --------------------------------------------------------------------------- boundaries
def _boundary(mask, frame=False):
    """One-pixel-wide inner edge of a boolean mask. ``frame`` also counts the image border as an edge."""
    border = {"borderType": cv2.BORDER_CONSTANT, "borderValue": 0} if frame else {}
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), **border)
    return mask & (eroded == 0)


def _boundary_scores(counts):
    """Boundary precision/recall/F1 from pixel counts. Undefined values are ``None``."""
    precision = counts["pred_matched"] / counts["pred_boundary_px"] if counts["pred_boundary_px"] else None
    recall = counts["gt_matched"] / counts["gt_boundary_px"] if counts["gt_boundary_px"] else None
    if precision is None and recall is None:
        f1 = None
    elif precision is None or recall is None:     # one side has no edge to score
        f1 = 1.0 if (precision or recall) == 1.0 else 0.0
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return dict(zip(_BOUNDARY_KEYS, (precision, recall, f1)))


def _boundary_metrics(gt, pred, tolerance):
    """Boundary counts and scores of two boolean masks, matching edges within ``tolerance`` pixels.

    Edges along the image frame are not scored, but the other mask's edge may match them, so a mask
    ending a few pixels short of the frame is not penalised.
    """
    gt_edge, pred_edge = _boundary(gt), _boundary(pred)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1))
    near_gt = cv2.dilate(_boundary(gt, frame=True).astype(np.uint8), disk) > 0
    near_pred = cv2.dilate(_boundary(pred, frame=True).astype(np.uint8), disk) > 0
    counts = {
        "pred_matched": int(np.count_nonzero(pred_edge & near_gt)),
        "pred_boundary_px": int(np.count_nonzero(pred_edge)),
        "gt_matched": int(np.count_nonzero(gt_edge & near_pred)),
        "gt_boundary_px": int(np.count_nonzero(gt_edge)),
    }
    return {**counts, **_boundary_scores(counts)}


def _pool_boundary(stats):
    """Sum the boundary counts of several classes/images, then score the totals."""
    stats = list(stats)
    return _boundary_scores({k: sum(m[k] for m in stats) for k in _BOUNDARY_COUNTS})


def _rounded(value):
    return None if value is None else round(value, 4)


# --------------------------------------------------------------------------- single image
class SegImageEvaluator(ImageEvaluator):
    """Evaluate one image's predicted masks against its GT masks."""

    _TASK_NAME = "SEGMENTATION"
    _VALID_METRICS = _METRICS

    def __init__(self, gt_path_or_data, pred_path_or_data, threshold=0.5, metric_type="iou"):
        super().__init__(gt_path_or_data, pred_path_or_data, threshold=threshold, metric_type=metric_type)

        self.width = int(self.gt_data.get("image_width") or self.pred_data.get("image_width") or 0)
        self.height = int(self.gt_data.get("image_height") or self.pred_data.get("image_height") or 0)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image_width / image_height are required in the GT (or prediction) json.")

        self.attributes = self.gt_data.get("attributes", {}) or {}
        self._masks = None
        self.semantic = {}          # {confidence: {class_id: pixel metrics}}
        self.boundary = {}          # {(confidence, tolerance): {class_id: boundary metrics}}

    # ---- masks (cached, but can be released to save memory on big datasets)
    def _load_masks(self):
        if self._masks is None:
            gts = [rasterize_instance(a, self.width, self.height) for a in self.gt_data.get("annotations", [])]
            preds = [rasterize_instance(p, self.width, self.height) for p in self.pred_data.get("predictions", [])]
            self._masks = (gts, preds)
        return self._masks

    def release_masks(self):
        """Free the rasterized masks (overlap matrices and semantic results stay cached)."""
        self._masks = None

    # ---- instance-level overlap matrices (replaces the bounding-box version)
    def _get_score_matrices(self, metric_type):
        eff_metric = metric_type.lower().strip() if metric_type is not None else self.metric_type
        if eff_metric in self._matrix_cache:
            return self._matrix_cache[eff_metric]

        gt_masks, pred_masks = self._load_masks()
        gt_by_class, pred_by_class = {}, {}
        for i, ann in enumerate(self.gt_data.get("annotations", [])):
            gt_by_class.setdefault(ann["class_id"], []).append((i, ann))
        for i, pred in enumerate(self.pred_data.get("predictions", [])):
            pred_by_class.setdefault(pred["class_id"], []).append((i, pred))

        class_data = {}
        for cid in set(gt_by_class) | set(pred_by_class):
            gts = gt_by_class.get(cid, [])
            preds = sorted(pred_by_class.get(cid, []), key=lambda it: it[1].get("confidence", 0.0), reverse=True)
            matrix = np.zeros((len(preds), len(gts)), dtype=float)
            for p_i, (p_idx, _) in enumerate(preds):
                pm = pred_masks[p_idx]
                pa = int(np.count_nonzero(pm))
                for g_i, (g_idx, _) in enumerate(gts):
                    gm = gt_masks[g_idx]
                    matrix[p_i, g_i] = _overlap(pm, gm, pa, int(np.count_nonzero(gm)), eff_metric)
            class_data[cid] = {"gts": gts, "preds": preds, "score_matrix": matrix}

        self._matrix_cache[eff_metric] = class_data
        return class_data

    def match_predictions(self, confidence_threshold, threshold=None, metric_type=None):
        """Overall (all classes) instance matching, aggregated from the per-class results."""
        eff_metric = metric_type.lower().strip() if metric_type is not None else self.metric_type
        agg = {"gt_count": 0, "prediction_count": 0, "tp": 0, "fp": 0, "fn": 0,
               "matched_scores": [], "metric_type": eff_metric}
        for cid in self._get_score_matrices(eff_metric):
            r = self.match_class_predictions(cid, confidence_threshold, threshold=threshold, metric_type=eff_metric)
            for k in ("gt_count", "prediction_count", "tp", "fp", "fn"):
                agg[k] += r[k]
            agg["matched_scores"].extend(r["matched_scores"])
        return agg

    # ---- semantic (pixel) level
    def _class_union(self, masks, items, cid, min_conf=None):
        out = np.zeros((self.height, self.width), dtype=bool)
        for idx, obj in items:
            if obj["class_id"] != cid:
                continue
            if min_conf is not None and obj.get("confidence", 0.0) < min_conf:
                continue
            out |= masks[idx]
        return out

    def get_semantic_stat(self, confidence_threshold=0.25):
        """Pixel metrics per class: all instances of a class merged into one mask."""
        key = round(float(confidence_threshold), 6)
        if key in self.semantic:
            return self.semantic[key]

        gt_masks, pred_masks = self._load_masks()
        gt_items = list(enumerate(self.gt_data.get("annotations", [])))
        pred_items = list(enumerate(self.pred_data.get("predictions", [])))
        cids = {a["class_id"] for _, a in gt_items} | {
            p["class_id"] for _, p in pred_items if p.get("confidence", 0.0) >= key}

        out = {}
        for cid in sorted(cids):
            gt_u = self._class_union(gt_masks, gt_items, cid)
            pr_u = self._class_union(pred_masks, pred_items, cid, key)
            out[cid] = _pixel_metrics(gt_u, pr_u)
            out[cid]["class_name"] = self.label_mapping.get(cid, str(cid))
        self.semantic[key] = out
        return out

    # ---- boundary level
    def _resolve_tolerance(self, tolerance):
        if tolerance is None:
            return max(1, round(_BOUNDARY_TOLERANCE_RATIO * float(np.hypot(self.width, self.height))))
        if tolerance < 0:
            raise ValueError(f"boundary tolerance must be >= 0 pixels, got {tolerance!r}")
        return int(round(tolerance))

    def get_boundary_stat(self, confidence_threshold=0.25, tolerance=None):
        """Boundary metrics per class, on the same merged masks as ``get_semantic_stat``.

        ``tolerance`` is in pixels; ``None`` means 0.8% of the image diagonal.
        """
        conf = round(float(confidence_threshold), 6)
        key = (conf, self._resolve_tolerance(tolerance))
        if key in self.boundary:
            return self.boundary[key]

        gt_masks, pred_masks = self._load_masks()
        gt_items = list(enumerate(self.gt_data.get("annotations", [])))
        pred_items = list(enumerate(self.pred_data.get("predictions", [])))
        out = {}
        for cid, semantic in self.get_semantic_stat(conf).items():
            gt_u = self._class_union(gt_masks, gt_items, cid)
            pr_u = self._class_union(pred_masks, pred_items, cid, conf)
            out[cid] = _boundary_metrics(gt_u, pr_u, key[1])
            out[cid]["class_name"] = semantic["class_name"]
        self.boundary[key] = out
        return out

    # ---- tables (detection tables plus the boundary columns)
    def get_stat(self, threshold=None, metric_type=None, confidence_thresholds=None, return_stat=True,
                 boundary_tolerance=None):
        super().get_stat(threshold=threshold, metric_type=metric_type,
                         confidence_thresholds=confidence_thresholds, return_stat=False)
        for row in self.results["overall"]:
            stat = self.get_boundary_stat(row["confidence_threshold"], boundary_tolerance)
            row.update(_pool_boundary(stat.values()))
        for row in self.results["per_class"]:
            stat = self.get_boundary_stat(row["confidence_threshold"], boundary_tolerance)
            row.update({k: stat[row["class_id"]][k] for k in _BOUNDARY_KEYS})

        if return_stat:
            metric_name = self.metric_type.upper()
            headers = ["GT", "Predictions", "TP", "FP", "FN", "Precision", "Recall", "F1",
                       f"Mean {metric_name}", *_BOUNDARY_COLUMNS]
            keys = ["gt_count", "prediction_count", "tp", "fp", "fn", "precision", "recall", "f1_score",
                    "mean_score", *_BOUNDARY_KEYS]
            for scope, rows, names in (("OVERALL", self.results["overall"], []),
                                       ("PER-CLASS", self.results["per_class"], ["class_name"])):
                table = [[r["confidence_threshold"], *[r[n] for n in names], *[_rounded(r[k]) for k in keys]]
                         for r in rows]
                print(f"\nSINGLE-IMAGE {scope} {self._TASK_NAME} METRICS ({metric_name}@{self.threshold})\n")
                print(tabulate(table, headers=["Confidence", *(["Class Name"] if names else []), *headers],
                               tablefmt="grid"))
        return None

    # ---- plotting
    def plot(self, confidence_threshold=0.25, title_prefix="", show=True, show_stats=False,
             threshold=None, metric_type=None, class_names=None, save_path=None):
        """GT | prediction | error map (green = correct, red = false positive, blue = missed)."""
        image_path = self.gt_data.get("image_path")
        if image_path and Path(image_path).exists():
            image = np.asarray(Image.open(image_path).convert("RGB").resize((self.width, self.height)))
        else:
            image = np.full((self.height, self.width, 3), 245, dtype=np.uint8)

        gt_masks, pred_masks = self._load_masks()
        gt_items = list(enumerate(self.gt_data.get("annotations", [])))
        pred_items = list(enumerate(self.pred_data.get("predictions", [])))
        target = _resolve_class_ids(class_names, self.label_mapping)
        cids = target if target is not None else (
            {a["class_id"] for _, a in gt_items} | {p["class_id"] for _, p in pred_items})

        gt_u = np.zeros((self.height, self.width), dtype=bool)
        pr_u = np.zeros_like(gt_u)
        for cid in cids:
            gt_u |= self._class_union(gt_masks, gt_items, cid)
            pr_u |= self._class_union(pred_masks, pred_items, cid, confidence_threshold)

        def overlay(mask, color, alpha=0.5):
            out = image.copy()
            out[mask] = ((1 - alpha) * out[mask] + alpha * np.array(color)).astype(np.uint8)
            return out

        err = image.copy()
        for mask, color in ((gt_u & pr_u, (0, 200, 0)), (pr_u & ~gt_u, (230, 0, 0)), (gt_u & ~pr_u, (0, 90, 255))):
            err = np.where(mask[..., None], (0.45 * err + 0.55 * np.array(color)).astype(np.uint8), err)

        m = _pixel_metrics(gt_u, pr_u)
        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
        axes[0].imshow(overlay(gt_u, (0, 200, 0))); axes[0].set_title(f"{title_prefix}Ground Truth".strip())
        axes[1].imshow(overlay(pr_u, (255, 140, 0)))
        axes[1].set_title(f"{title_prefix}Predictions (Confidence >= {confidence_threshold})".strip())
        axes[2].imshow(err); axes[2].set_title("Error map: green=TP  red=FP  blue=FN")
        for ax in axes:
            ax.axis("off")

        iou = "n/a" if m["iou"] is None else f"{m['iou']:.3f}"
        dice = "n/a" if m["dice"] is None else f"{m['dice']:.3f}"
        if show_stats:
            axes[2].text(0.02, 0.98, f"IoU: {iou}\nDice: {dice}", transform=axes[2].transAxes, fontsize=11,
                         va="top", color="lime", weight="bold",
                         bbox=dict(boxstyle="round", facecolor="black", alpha=0.8, edgecolor="none"))
            print(f"\n--- Pixel metrics: {title_prefix} (conf >= {confidence_threshold}) ---")
            print(tabulate([[m["gt_area"], m["pred_area"], m["inter"], iou, dice]],
                           headers=["GT px", "Pred px", "Inter px", "IoU", "Dice"], tablefmt="grid"))
        plt.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=70)
        if show:
            plt.show()
        plt.close(fig)


# --------------------------------------------------------------------------- dataset
class SegDatasetEvaluator(DatasetEvaluator):
    """Evaluate a folder of GT jsons against a folder of prediction jsons.

    ``get_stat`` adds, on top of the detection tables (instance TP/FP/FN, AP, mAP):
    ``semantic_df`` (pixel IoU/Dice per confidence threshold) and ``image_df`` (one row per image).
    Boundary precision/recall/F1 are columns of ``overall_df``, ``per_class_df``, ``semantic_df``
    and ``image_df``.
    """

    _VALID_METRICS = _METRICS

    def __init__(self, gt_dir, pred_dir, threshold=0.5, metric_type="iou", num_workers=None):
        super().__init__(gt_dir, pred_dir, threshold=threshold, metric_type=metric_type, num_workers=num_workers)
        self.semantic_df = None
        self.image_df = None
        self.semantic_conf = None
        self.boundary_tolerance = None          # pixels; None = 0.8% of each image's diagonal
        self.n_gt_empty = self.n_gt_empty_false_alarm = 0

    def _process_single_image(self, args):
        image_id, gt_path, pred_path, thresh, metric_t, conf_threshs = args
        ev = SegImageEvaluator(gt_path, pred_path, threshold=thresh, metric_type=metric_t)
        ev.get_stat(threshold=thresh, metric_type=metric_t, confidence_thresholds=conf_threshs, return_stat=False,
                    boundary_tolerance=self.boundary_tolerance)     # computed while the masks are loaded
        ev._get_score_matrices(metric_t)
        for ct in conf_threshs:
            ev.get_semantic_stat(ct)
        ev.release_masks()      # 1000 full-size masks would not fit in memory
        return image_id, ev

    def get_stat(self, threshold=None, metric_type=None, confidence_thresholds=None, return_stat=True,
                 num_workers=None, semantic_conf=0.25, boundary_tolerance=None):
        if confidence_thresholds is None:
            confidence_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9]
        confidence_thresholds = sorted({round(float(c), 6) for c in confidence_thresholds} | {round(float(semantic_conf), 6)})
        self.boundary_tolerance = boundary_tolerance
        super().get_stat(threshold=threshold, metric_type=metric_type, confidence_thresholds=confidence_thresholds,
                         return_stat=False, num_workers=num_workers)     # printed below, with boundary columns
        self.semantic_conf = round(float(semantic_conf), 6)
        self._add_boundary_columns(confidence_thresholds)
        self._build_semantic(confidence_thresholds)

        if return_stat:
            self._print_instance_tables()
            print(f"\nDATASET-LEVEL SEMANTIC (PIXEL) METRICS - {len(self.image_df)} images\n")
            print(tabulate(self.semantic_df.values, headers=self.semantic_df.columns, tablefmt="grid"))
            print(f"\nImages with no GT: {self.n_gt_empty}  (false alarms at conf {self.semantic_conf}: "
                  f"{self.n_gt_empty_false_alarm})")
        return None

    # ---- aggregation
    def _add_boundary_columns(self, confidence_thresholds):
        """Add pooled boundary metrics to the instance-level results and DataFrames."""
        overall, per_class = {}, {}
        for ct in confidence_thresholds:
            by_class = {}
            for ev in self.all_image_object.values():
                for cid, m in ev.get_boundary_stat(ct, self.boundary_tolerance).items():
                    by_class.setdefault(cid, []).append(m)
            overall[ct] = _pool_boundary(m for stats in by_class.values() for m in stats)
            per_class.update({(ct, cid): _pool_boundary(stats) for cid, stats in by_class.items()})

        no_data = dict.fromkeys(_BOUNDARY_KEYS)
        for row in self.results["overall"]:
            row.update(overall[row["confidence_threshold"]])
        for row in self.results["per_class"]:
            row.update(per_class.get((row["confidence_threshold"], row["class_id"]), no_data))
        for df, rows in ((self.overall_df, self.results["overall"]), (self.per_class_df, self.results["per_class"])):
            for column, key in zip(_BOUNDARY_COLUMNS, _BOUNDARY_KEYS):
                df[column] = [_rounded(r[key]) for r in rows]

    def _print_instance_tables(self):
        metric_name = self.metric_type.upper()
        for title, df in ((f"OVERALL METRICS ({metric_name}@{self.threshold})", self.overall_df),
                          (f"PER-CLASS METRICS ({metric_name}@{self.threshold})", self.per_class_df),
                          (f"AP ({metric_name})", self.ap_df)):
            print(f"\nDATASET-LEVEL {title}\n")
            print(tabulate(df.values, headers=df.columns, tablefmt="grid"))
        map_rows = [[f"mAP@{self.threshold}", round(self.map_at_threshold, 4)]]
        if self.threshold != 0.5:
            map_rows.append(["mAP@0.5", round(self.map_50, 4)])
        map_rows.append(["mAP@0.5:0.95", round(self.map_50_95, 4)])
        print(f"\nDATASET-LEVEL mAP ({metric_name})\n")
        print(tabulate(map_rows, headers=["Metric", "Score"], tablefmt="grid"))

    def _build_semantic(self, confidence_thresholds):
        rows = []
        for ct in confidence_thresholds:
            I = U = G = P = 0
            ious, ious_gt, dices_gt = [], [], []
            for ev in self.all_image_object.values():
                for m in ev.get_semantic_stat(ct).values():
                    I += m["inter"]; U += m["union"]; G += m["gt_area"]; P += m["pred_area"]
                    if m["iou"] is not None:
                        ious.append(m["iou"])
                    if m["gt_area"] > 0:
                        ious_gt.append(m["iou"] or 0.0)
                        dices_gt.append(m["dice"] or 0.0)
            boundary = _pool_boundary(m for ev in self.all_image_object.values()
                                      for m in ev.get_boundary_stat(ct, self.boundary_tolerance).values())
            rows.append([
                ct,
                round(I / U, 4) if U else None,                       # pooled IoU (every pixel counts equally)
                round(2 * I / (G + P), 4) if (G + P) else None,       # pooled Dice
                round(I / P, 4) if P else None,
                round(I / G, 4) if G else None,
                round(float(np.mean(ious_gt)), 4) if ious_gt else None,   # mean per-image IoU, images with GT
                round(float(np.mean(dices_gt)), 4) if dices_gt else None,
                round(float(np.mean(ious)), 4) if ious else None,         # mean per-image IoU, GT or pred present
                *[_rounded(boundary[k]) for k in _BOUNDARY_KEYS],         # pooled over edge pixels
            ])
        self.semantic_df = pd.DataFrame(rows, columns=[
            "Confidence", "Pooled IoU", "Pooled Dice", "Pixel Precision", "Pixel Recall",
            "Mean IoU (GT imgs)", "Mean Dice (GT imgs)", "Mean IoU (GT or pred)",
            *_BOUNDARY_COLUMNS])

        img_rows = []
        self.n_gt_empty = self.n_gt_empty_false_alarm = 0
        for image_id, ev in self.all_image_object.items():
            stat = ev.get_semantic_stat(self.semantic_conf)
            gt_area = sum(m["gt_area"] for m in stat.values())
            pred_area = sum(m["pred_area"] for m in stat.values())
            inter = sum(m["inter"] for m in stat.values())
            union = sum(m["union"] for m in stat.values())
            if gt_area == 0:
                self.n_gt_empty += 1
                self.n_gt_empty_false_alarm += int(pred_area > 0)
            iou = inter / union if union else None
            dice = 2 * inter / (gt_area + pred_area) if (gt_area + pred_area) else None
            row = {"image_id": image_id, "iou": iou, "dice": dice, "gt_px": gt_area, "pred_px": pred_area,
                   "precision": inter / pred_area if pred_area else None,
                   "recall": inter / gt_area if gt_area else None}
            row.update(_pool_boundary(ev.get_boundary_stat(self.semantic_conf, self.boundary_tolerance).values()))
            row.update({f"attr:{k}": v for k, v in ev.attributes.items()})
            img_rows.append(row)
        # keep the columns when there are no images, so worst() / group_stat() still work
        columns = None if img_rows else ["image_id", "iou", "dice", "gt_px", "pred_px", "precision", "recall",
                                        *_BOUNDARY_KEYS]
        self.image_df = pd.DataFrame(img_rows, columns=columns)

    # ---- analysis helpers
    def worst(self, n=20, metric="iou", gt_only=True):
        """The ``n`` images with the lowest per-image ``metric`` (iou / dice / recall / precision / boundary_f1 ...)."""
        if self.image_df is None:
            self.get_stat(return_stat=False)
        df = self.image_df
        if gt_only:
            df = df[df["gt_px"] > 0]
        return df.dropna(subset=[metric]).sort_values(metric).head(n).reset_index(drop=True)

    def group_stat(self, by, metric="iou"):
        """Per-image ``metric`` grouped by a GT attribute, e.g. ``by="timeofday"`` -> count/mean/median."""
        if self.image_df is None:
            self.get_stat(return_stat=False)
        col = by if by in self.image_df.columns else f"attr:{by}"
        if col not in self.image_df.columns:
            raise KeyError(f"No attribute {by!r}. Available: {[c for c in self.image_df.columns if c.startswith('attr:')]}")
        df = self.image_df[self.image_df["gt_px"] > 0]
        return (df.groupby(col)[metric].agg(images="count", mean="mean", median="median", p10=lambda s: s.quantile(0.1))
                .round(4).sort_values("mean").reset_index())

    def plot_worst(self, n=5, metric="iou", confidence_threshold=None, show=True, save_dir=None):
        """Plot the ``n`` worst images; with ``save_dir`` also save ``<rank>_<image_id>.png`` files."""
        worst_rows = self.worst(n, metric)      # runs get_stat() first if needed, which sets semantic_conf
        conf = self.semantic_conf if confidence_threshold is None else confidence_threshold
        for rank, (_, row) in enumerate(worst_rows.iterrows(), start=1):
            self.all_image_object[row["image_id"]].plot(
                confidence_threshold=conf, title_prefix=f"[{row['image_id']}] ", show=show, show_stats=show,
                save_path=None if save_dir is None else Path(save_dir) / f"{rank:02d}_{row['image_id']}.png")

    def plot_iou_hist(self, bins=20, show=True):
        if self.image_df is None:
            self.get_stat(return_stat=False)
        vals = self.image_df[self.image_df["gt_px"] > 0]["iou"].dropna()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(vals, bins=bins, range=(0, 1), color="#4c72b0")
        ax.set_xlabel("per-image IoU"); ax.set_ylabel("images"); ax.set_title(f"Per-image IoU (mean {vals.mean():.3f})")
        plt.tight_layout()
        if show:
            plt.show()
        plt.close(fig)

    def filter(self, *args, **kwargs):
        new = super().filter(*args, **kwargs)
        new.semantic_df = new.image_df = None
        return new
