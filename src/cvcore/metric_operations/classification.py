# 2 classes 
# 1st class - -init(gt-path,path pred)images data - plot() ,get_Stat(), _calculate metrics
# 
import json
import math
import os
from ..plot_operations import image_row, image_grid 
from copy import deepcopy
from tabulate import tabulate
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

__all__ = ["Image", "Dataset"]


class Image:
    def __init__(self, gt_json_path, pred_json_path,unique_classes,classification_type):
        self.gt_json = self._load_json(gt_json_path)
        self.pred_json = self._load_json(pred_json_path)

        self.image_path = self.gt_json.get("image_path", "")
        if not isinstance(self.image_path, str):
            raise TypeError("'image_path' must be a string.")

        if self.image_path.strip() == "":
            raise ValueError("'image_path' cannot be empty.")
        
        if not isinstance(unique_classes, (list, tuple, set)):
            raise TypeError(
                "'unique_classes' must be a list, tuple, or set."
            )

        if len(unique_classes) == 0:
            raise ValueError("'unique_classes' cannot be empty.")

        # a set has no fixed order, so sort it: for "binary" the second class is the positive one
        # (pass a list [negative, positive] to choose it yourself)
        self.unique_classes = sorted(unique_classes, key=str) if isinstance(unique_classes, set) else list(unique_classes)
        if not isinstance(classification_type, str):
            raise TypeError(
                f"'classification_type' must be a string, got {type(classification_type).__name__}."
            )

        self.classification_type = classification_type.lower()
        self.labels = self.gt_json.get("labels")
        self.predictions = self.pred_json.get("predictions")
        self.confidence_scores = self.pred_json.get("confidence_scores", [])

        if self.labels is None:
            raise ValueError("Missing required key 'labels' in ground-truth JSON.")

        if self.predictions is None:
            raise ValueError("Missing required key 'predictions' in prediction JSON.")

        self._validate_inputs(self.labels, self.predictions)

        if self.confidence_scores and len(self.confidence_scores) != len(self.predictions):
            raise ValueError(
                f"'confidence_scores' has {len(self.confidence_scores)} values but there are "
                f"{len(self.predictions)} predictions."
            )
        
        metrics = self._calculate_confusion_matrix(
            self.labels,
            self.predictions
        )

        self.statistics = self._calculate_classification_metrics(
            metrics
        )
    def _validate_inputs(self, labels, predictions):
        """
        Validate the labels and predictions for a single image.

        Parameters
        ----------
        labels : list
            Ground-truth labels.

        predictions : list
            Predicted labels.

        Raises
        ------
        TypeError
            If labels or predictions are not lists.

        ValueError
            If the inputs are invalid.
        """

        # ---------------------------------------------------------
        # Type Validation
        # ---------------------------------------------------------

        if not isinstance(labels, list):
            raise TypeError(
                f"'labels' must be a list, got {type(labels).__name__}."
            )

        if not isinstance(predictions, list):
            raise TypeError(
                f"'predictions' must be a list, got {type(predictions).__name__}."
            )

        # ---------------------------------------------------------
        # Empty Validation
        # ---------------------------------------------------------

        if len(labels) == 0:
            raise ValueError("'labels' cannot be empty.")

        # ---------------------------------------------------------
        # Duplicate Validation
        # ---------------------------------------------------------

        if len(labels) != len(set(labels)):
            raise ValueError(
                "Duplicate labels found in ground-truth."
            )

        if len(predictions) != len(set(predictions)):
            raise ValueError(
                "Duplicate labels found in predictions."
            )

        # ---------------------------------------------------------
        # Label Validation
        # ---------------------------------------------------------

        for label in labels:
            if label not in self.unique_classes:
                raise ValueError(
                    f"Unknown ground-truth label '{label}'. "
                    f"Expected one of {self.unique_classes}."
                )

        for prediction in predictions:
            if prediction not in self.unique_classes:
                raise ValueError(
                    f"Unknown prediction label '{prediction}'. "
                    f"Expected one of {self.unique_classes}."
                )

        # ---------------------------------------------------------
        # Classification-Type Validation
        # ---------------------------------------------------------

        if self.classification_type in ("binary", "multiclass"):

            if len(labels) != 1:
                raise ValueError(
                    f"{self.classification_type} classification "
                    "requires exactly one ground-truth label."
                )

            if len(predictions) != 1:
                raise ValueError(
                    f"{self.classification_type} classification "
                    "requires exactly one predicted label."
                )

        elif self.classification_type == "multilabel":

            if len(labels) < 1:
                raise ValueError(
                    "Multilabel classification requires at least "
                    "one ground-truth label."
                )

        else:
            raise ValueError(
                "classification_type must be one of "
                "['binary', 'multiclass', 'multilabel']."
            )
    def _load_json(self, path):
        try:
            with open(path, "r") as file:
                data = json.load(file)

        except FileNotFoundError:
            raise FileNotFoundError(f"JSON file not found: {path}")

        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON format: {path}")

        if not isinstance(data, dict):
            raise ValueError(
                f"Expected JSON object (dictionary), got {type(data).__name__}."
            )

        return data

    def plot(self):
        """
        Display the image along with its ground-truth labels,
        predicted labels, and confidence scores.

        Returns
        -------
        None
        """
        print(f"Classification Type: {self.classification_type}")
        print(f"Image Path: {self.image_path}")
        print(f"Ground Truth: {self.labels}")

        for label, score in zip(self.predictions, self.confidence_scores):
            print(f"{label} : {score}")

        image_row(image=self.image_path)
    def get_stat(self, display_stats=True):
        """
        Display image-level and class-level statistics.

        Parameters
        ----------
        display_stats : bool, default=True
            Whether to print the computed statistics.

        Returns
        -------
        None
        """

        labels = self.labels
        predictions = self.predictions

        metrics = self._calculate_confusion_matrix(
            labels,
            predictions
        )

        metrics = self._calculate_classification_metrics(
            metrics
        )

        self.statistics = metrics

        if display_stats:
            self._calculate_metrics(self.statistics)

        return None

    def _calculate_metrics(self, metrics):
        """
        Display image-level and class-level statistics in tabular format.

        Parameters
        ----------
        metrics : dict
            Dictionary containing image-level and class-level metrics.

        Returns
        -------
        None
        """

        # ---------------------------------------------------------
        # Image-Level Statistics
        # ---------------------------------------------------------

        image = metrics["image"]

        image_table = [[
            image["tp"],
            image["fp"],
            image["fn"],
            image["tn"],
            round(image["precision"], 4),
            round(image["recall"], 4),
            round(image["f1"], 4),
            round(image["accuracy"], 4)
        ]]

        print("\nImage-Level Statistics\n")

        print(
            tabulate(
                image_table,
                headers=[
                    "TP",
                    "FP",
                    "FN",
                    "TN",
                    "Precision",
                    "Recall",
                    "F1",
                    "Accuracy"
                ],
                tablefmt="grid"
            )
        )

        # ---------------------------------------------------------
        # Class-Level Statistics
        # ---------------------------------------------------------

        class_table = []

        for class_name, values in metrics["classes"].items():

            class_table.append([
                class_name,
                values["tp"],
                values["fp"],
                values["fn"],
                values["tn"],
                round(values["precision"], 4),
                round(values["recall"], 4),
                round(values["f1"], 4),
                round(values["accuracy"], 4)
            ])

        print("\nClass-Level Statistics\n")

        print(
            tabulate(
                class_table,
                headers=[
                    "Class",
                    "TP",
                    "FP",
                    "FN",
                    "TN",
                    "Precision",
                    "Recall",
                    "F1",
                    "Accuracy"
                ],
                tablefmt="grid"
            )
        )


    def _calculate_confusion_matrix(self, labels, predictions):
        """
        Calculate image-level and class-level confusion matrices.

        Parameters
        ----------
        labels : list
            Ground-truth labels for a single image.

        predictions : list
            Predicted labels for a single image.

        Returns
        -------
        dict
            {
                "image": {...},
                "classes": {
                    class_name: {...}
                }
            }
        """

        
        # Metric Template
        metric_template = {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "precision": 0,
            "recall": 0,
            "f1": 0,
            "accuracy": 0
        }
        # Initialize Metrics Dictionary
        metrics = {
            "image": deepcopy(metric_template),
            "classes": {}
        }

        for class_name in self.unique_classes:
            metrics["classes"][class_name] = deepcopy(metric_template)
        gt_set = set(labels)
        pred_set = set(predictions)

        # image - level confusion matrix

        image_metric = metrics["image"]
        if self.classification_type == "binary":
            # Treat second class (or first if 1 class provided) as the positive target
            pos_class = self.unique_classes[1] if len(self.unique_classes) > 1 else self.unique_classes[0]
            gt_pos = labels[0] == pos_class
            pred_pos = predictions[0] == pos_class

            if gt_pos and pred_pos:
                image_metric["tp"] = 1
            elif not gt_pos and pred_pos:
                image_metric["fp"] = 1
            elif gt_pos and not pred_pos:
                image_metric["fn"] = 1
            else:
                image_metric["tn"] = 1

        elif self.classification_type == "multiclass":
            # Single-label multiclass accuracy (Total instances = 1)
            if labels[0] == predictions[0]:
                image_metric["tp"] = 1
            else:
                image_metric["fp"] = 1
                image_metric["fn"] = 1

        else: # multilabel
            image_metric["tp"] = len(gt_set & pred_set)
            image_metric["fp"] = len(pred_set - gt_set)
            image_metric["fn"] = len(gt_set - pred_set)
            image_metric["tn"] = (
                len(self.unique_classes)
                - image_metric["tp"]
                - image_metric["fp"]
                - image_metric["fn"]
            )
        # class-level confusion matrix

        for class_name in self.unique_classes:
            class_metric = metrics["classes"][class_name]

            gt_present = class_name in gt_set
            pred_present = class_name in pred_set

            if gt_present and  pred_present:
                class_metric["tp"] = 1
            elif (not gt_present) and pred_present :
                class_metric["fp"] = 1
            elif gt_present and (not pred_present) :
                class_metric["fn"] = 1
            else:
                class_metric["tn"] = 1

        return metrics
  
    def _calculate_classification_metrics(self, metrics, zero_division=0.0):
        """
        Calculate precision, recall, F1-score and accuracy from
        confusion matrix values.

        Parameters
        ----------
        metrics : dict
            Output from _calculate_confusion_matrix().
        zero_division : float, default=0.0
            Value to return when division by zero occurs.

        Returns
        -------
        dict
            Metrics dictionary with classification metrics filled.
        """
        def _compute(m):
            tp, fp, fn, tn = m["tp"], m["fp"], m["fn"], m["tn"]
            
            m["precision"] = tp / (tp + fp) if (tp + fp) > 0 else zero_division
            m["recall"] = tp / (tp + fn) if (tp + fn) > 0 else zero_division
            
            p, r = m["precision"], m["recall"]
            m["f1"] = (2 * p * r) / (p + r) if (p + r) > 0 else zero_division
            
            total = tp + fp + fn + tn
            m["accuracy"] = (tp + tn) / total if total > 0 else zero_division

        # Compute for image-level metrics
        _compute(metrics["image"])
        if self.classification_type == "multiclass":
            # one decision per image: accuracy is correct / images (same as recall)
            metrics["image"]["accuracy"] = metrics["image"]["recall"]

        # Compute for class-level metrics
        for class_metric in metrics["classes"].values():
            _compute(class_metric)

        return metrics
 # CLASS 2 : - Dataset 
class Dataset :

    def __init__(
    self,
    gt_json_dir=None,
    pred_json_dir=None,
    unique_classes=None,
    classification_type=None,
    image_objects=None,
    num_workers=8
    ):
        if not isinstance(unique_classes, (list, tuple, set)):
            raise TypeError("'unique_classes' must be a list, tuple, or set.")
        if not isinstance(classification_type, str):
            raise TypeError(
                f"'classification_type' must be a string, got {type(classification_type).__name__}."
            )
        self.gt_json_dir = gt_json_dir
        self.pred_json_dir = pred_json_dir
        # a set has no fixed order, so sort it: for "binary" the second class is the positive one
        # (pass a list [negative, positive] to choose it yourself)
        self.unique_classes = sorted(unique_classes, key=str) if isinstance(unique_classes, set) else list(unique_classes)
        self.classification_type = classification_type.lower()
        self.num_workers = num_workers

        if image_objects is None:
            self._validate_inputs()
            self.image_objects = self._load_datasets()
        else :
            self.image_objects = image_objects
        metrics = self._calculate_confusion_matrix()
        self.statistics = self._calculate_classification_metrics(metrics)
        self.dataset_statistics =self._calculate_dataset_metrics()
        self.num_images = len(self.image_objects)
        
    def _validate_inputs(self):
        """
        Validate the dataset inputs.

        This method validates:

        - Ground-truth JSON directory.
        - Prediction JSON directory.
        - unique_classes.
        - classification_type.
        - Matching ground-truth and prediction JSON files.

        Returns
        -------
        None
        """
        #dir type validation
        
        if not isinstance(self.gt_json_dir, (str, os.PathLike)):
            raise TypeError(
                f"'gt_json_dir' must be a string or path, got "
                f"{type(self.gt_json_dir).__name__}."
            )

        if not isinstance(self.pred_json_dir, (str, os.PathLike)):
            raise TypeError(
                f"'pred_json_dir' must be a string or path, got "
                f"{type(self.pred_json_dir).__name__}."
            )

        # ---------------------------------------------------------
        # Directory Existence Validation
        # ---------------------------------------------------------

        if not os.path.isdir(self.gt_json_dir):
            raise FileNotFoundError(
                f"Ground-truth directory not found: {self.gt_json_dir}"
            )

        if not os.path.isdir(self.pred_json_dir):
            raise FileNotFoundError(
                f"Prediction directory not found: {self.pred_json_dir}"
            )

       
        # unique_classes Validation

        if not isinstance(self.unique_classes, (list, tuple, set)):
            raise TypeError(
                "'unique_classes' must be a list, tuple, or set."
            )

        if len(self.unique_classes) == 0:
            raise ValueError(
                "'unique_classes' cannot be empty."
            )

        # classification_type Validation

        if not isinstance(self.classification_type, str):
            raise TypeError(
                "'classification_type' must be a string."
            )

        self.classification_type = self.classification_type.lower()

        if self.classification_type not in (
            "binary",
            "multiclass",
            "multilabel"
        ):
            raise ValueError(
                "'classification_type' must be one of "
                "['binary', 'multiclass', 'multilabel']."
            )

        # Read JSON Files
        gt_files = sorted([
            file
            for file in os.listdir(self.gt_json_dir)
            if file.endswith(".json")
        ])

        pred_files = sorted([
            file
            for file in os.listdir(self.pred_json_dir)
            if file.endswith(".json")
        ])

       
        # Empty Directory Validation

        if len(gt_files) == 0:
            raise ValueError(
                "Ground-truth directory contains no JSON files."
            )

        if len(pred_files) == 0:
            raise ValueError(
                "Prediction directory contains no JSON files."
            )
        # Number of Files Validation
        if len(gt_files) != len(pred_files):
            raise ValueError(
                "Ground-truth and prediction directories must "
                "contain the same number of JSON files."
            )
        # Filename Validation

        if set(gt_files) != set(pred_files):

            missing_predictions = sorted(
                set(gt_files) - set(pred_files)
            )

            missing_ground_truth = sorted(
                set(pred_files) - set(gt_files)
            )

            error_message = (
                "Ground-truth and prediction JSON filenames do not match.\n"
            )

            if missing_predictions:
                error_message += (
                    f"Missing prediction files: {missing_predictions}\n"
                )

            if missing_ground_truth:
                error_message += (
                    f"Missing ground-truth files: {missing_ground_truth}"
                )

            raise ValueError(error_message)
        # Create Matched JSON Pairs

        self.json_pairs = []

        for filename in gt_files:

            gt_path = os.path.join(
                self.gt_json_dir,
                filename
            )

            pred_path = os.path.join(
                self.pred_json_dir,
                filename
            )

            self.json_pairs.append(
                (gt_path, pred_path)
            )
         
    def _create_image_object(self,json_pair):
        """
        Create an Image object from a ground-truth and prediction JSON pair.

        Parameters
        ----------
        json_pair : tuple
            Tuple containing:

            - Ground-truth JSON path.
            - Prediction JSON path.

        Returns
        -------
        tuple"""
        gt_json_path,pred_json_path=json_pair
        image=Image(
            gt_json_path=gt_json_path,
            pred_json_path=pred_json_path,
            unique_classes=self.unique_classes,
            classification_type=self.classification_type
        )
        return image.image_path, image
    

    def _load_datasets(self):
        """
        Load the dataset by creating Image objects in parallel.

        Returns
        -------
        dict
            Dictionary containing Image objects.
        """

        image_objects = {}
        source_files = {}      # image_path -> first json file that used it

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:

            futures = [
                executor.submit(
                    self._create_image_object,
                    json_pair
                )
                for json_pair in self.json_pairs
            ]

            with tqdm(
                total=len(futures),
                desc="Loading Dataset",
                unit="image"
            ) as progress_bar:

                # Read the results in submission order (not completion order) so that
                # image_objects always has the same, sorted-by-file-name order.
                for (gt_path, _), future in zip(self.json_pairs, futures):

                    image_path, image_object = future.result()

                    if image_path in source_files:
                        raise ValueError(
                            f"'{os.path.basename(gt_path)}' and '{source_files[image_path]}' "
                            f"have the same image_path: {image_path!r}."
                        )
                    source_files[image_path] = os.path.basename(gt_path)
                    image_objects[image_path] = image_object

                    progress_bar.update(1)

        return image_objects
    
    def _calculate_confusion_matrix(self):
        """
        Calculate dataset-level image and class confusion matrices.

        Returns
        -------
        dict
            Dictionary containing aggregated confusion matrices.

            {
                "image": {...},
                "classes": {
                    class_name: {...}
                }
            }
        """

        # ---------------------------------------------------------
        # Metric Template
        # ---------------------------------------------------------

        metric_template = {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "precision": 0,
            "recall": 0,
            "f1": 0,
            "accuracy": 0
        }
        # Initialize Metrics Dictionary
        metrics = {
            "image": deepcopy(metric_template),
            "classes": {}
        }

        for class_name in self.unique_classes:
            metrics["classes"][class_name] = deepcopy(metric_template)

        # Aggregate Image Statistics
        for image in self.image_objects.values():

            image_statistics = image.statistics

            # Image-Level
            for metric_name in ("tp", "fp", "fn", "tn"):

                metrics["image"][metric_name] += (
                    image_statistics["image"][metric_name]
                )
            # Class-Level
            for class_name in self.unique_classes:

                for metric_name in ("tp", "fp", "fn", "tn"):

                    metrics["classes"][class_name][metric_name] += (
                        image_statistics["classes"][class_name][metric_name]
                    )

        return metrics
    def _calculate_metrics(self, metric):
        """
        Calculate precision, recall, F1-score and accuracy
        from confusion matrix values.

        Parameters
        ----------
        metric : dict
            Dictionary containing:

            - tp
            - fp
            - fn
            - tn

        Returns
        -------
        None
        """

        tp = metric["tp"]
        fp = metric["fp"]
        fn = metric["fn"]
        tn = metric["tn"]

        # ---------------------------------------------------------
        # Precision
        # ---------------------------------------------------------

        if tp + fp > 0:
            metric["precision"] = tp / (tp + fp)

        # ---------------------------------------------------------
        # Recall
        # ---------------------------------------------------------

        if tp + fn > 0:
            metric["recall"] = tp / (tp + fn)

        # ---------------------------------------------------------
        # F1-Score
        # ---------------------------------------------------------

        precision = metric["precision"]
        recall = metric["recall"]

        if precision + recall > 0:
            metric["f1"] = (
                2 * precision * recall
            ) / (precision + recall)

        # ---------------------------------------------------------
        # Accuracy
        # ---------------------------------------------------------

        total = tp + fp + fn + tn

        if total > 0:
            metric["accuracy"] = (
                tp + tn
            ) / total
    def _calculate_classification_metrics(self, metrics):
        """
        Calculate precision, recall, F1-score and accuracy
        for dataset-level image and class statistics.

        Parameters
        ----------
        metrics : dict
            Output from _calculate_confusion_matrix().

        Returns
        -------
        dict
            Metrics dictionary with classification metrics.
        """
        # Image-Level Metrics
    
        self._calculate_metrics(
            metrics["image"]
        )
        if self.classification_type == "multiclass":
            # one decision per image: accuracy is correct / images (same as recall)
            metrics["image"]["accuracy"] = metrics["image"]["recall"]
        # Class-Level Metrics

        for class_metric in metrics["classes"].values():

            self._calculate_metrics(
                class_metric
            )

        return metrics
    
    def _calculate_dataset_metrics(self):
        """
        Calculate dataset-level micro, macro and weighted
        classification metrics.

        Returns
        -------
        dict
            {
                "micro": {...},
                "macro": {...},
                "weighted": {...}
            }
        """

        class_metrics = self.statistics["classes"]

        dataset_metrics = {
            "micro": {},
            "macro": {},
            "weighted": {}
        }
        # Micro Metrics

        total_tp = 0
        total_fp = 0
        total_fn = 0

        for metrics in class_metrics.values():

            total_tp += metrics["tp"]
            total_fp += metrics["fp"]
            total_fn += metrics["fn"]

        micro_precision = (
            total_tp / (total_tp + total_fp)
            if (total_tp + total_fp) > 0
            else 0
        )

        micro_recall = (
            total_tp / (total_tp + total_fn)
            if (total_tp + total_fn) > 0
            else 0
        )

        micro_f1 = (
            2 * micro_precision * micro_recall /
            (micro_precision + micro_recall)
            if (micro_precision + micro_recall) > 0
            else 0
        )

        dataset_metrics["micro"] = {
            "precision": micro_precision,
            "recall": micro_recall,
            "f1": micro_f1
        }

        
        # Macro Metrics

        num_classes = len(class_metrics)

        macro_precision = sum(
            metric["precision"]
            for metric in class_metrics.values()
        ) / num_classes

        macro_recall = sum(
            metric["recall"]
            for metric in class_metrics.values()
        ) / num_classes

        macro_f1 = sum(
            metric["f1"]
            for metric in class_metrics.values()
        ) / num_classes

        dataset_metrics["macro"] = {
            "precision": macro_precision,
            "recall": macro_recall,
            "f1": macro_f1
        }
        # Weighted Metrics

        supports = {
            class_name: (
                metric["tp"] + metric["fn"]
            )
            for class_name, metric in class_metrics.items()
        }

        total_support = sum(supports.values())

        weighted_precision = 0
        weighted_recall = 0
        weighted_f1 = 0

        if total_support > 0:

            for class_name, metric in class_metrics.items():

                weight = supports[class_name] / total_support

                weighted_precision += (
                    metric["precision"] * weight
                )

                weighted_recall += (
                    metric["recall"] * weight
                )

                weighted_f1 += (
                    metric["f1"] * weight
                )

        dataset_metrics["weighted"] = {
            "precision": weighted_precision,
            "recall": weighted_recall,
            "f1": weighted_f1
        }

        return dataset_metrics
    

    def _print_dataset_table(self):
        """
        Display dataset-level statistics in taabular format.
        Returns:
        None
        """
        table=[]
        for metric_name,values in self.dataset_statistics.items():
            table.append([
                metric_name.capitalize(),
                round(values["precision"],4),
                round(values["recall"],4),
                round(values["f1"],4)
            ])
        print("\nDataset-Level Statistics\n")

        print(
            tabulate(table,headers=["Metric","Precision","Recall","F1"],tablefmt="grid")
        )

    def _print_image_table(self):
        """
        Display image-level statistics in tabular format.
        Returns : None
        
        """
        image = self.statistics["image"]
        table = [[
            image["tp"],
            image["fp"],
            image["fn"],
            image["tn"],
            round(image["precision"], 4),
            round(image["recall"], 4),
            round(image["f1"], 4),
            round(image["accuracy"], 4)
        ]]

        print("\nImage-Level Statistics\n")
        print(tabulate(table,headers=["TP","FP","FN","TN","Precision","Recall","F1","Accuracy"],tablefmt="grid"))
    def _print_class_table(self):
        """
        Display class-level statistics in tabular format.

        Returns
        -------
        None
        """

        table = []

        for class_name, values in self.statistics["classes"].items():

            table.append([
                class_name,
                values["tp"],
                values["fp"],
                values["fn"],
                values["tn"],
                round(values["precision"], 4),
                round(values["recall"], 4),
                round(values["f1"], 4),
                round(values["accuracy"], 4)
            ])

        print("\nClass-Level Statistics\n")

        print(tabulate(table,headers=["Class","TP","FP","FN","TN","Precision","Recall","F1","Accuracy"],tablefmt="grid"))

    def get_stat(self,display_stats=True): 
        """
        Display dataset, image and class level statistics.
        Paramters
        ---------
        display_stats : bool,default = True
            Whethher to display the statistics.

        Returns
        -------
        None
        """

        if not isinstance(display_stats,bool):
            raise TypeError(
                f"'display_stats' must be a bool, got {type(display_stats).__name__}"
            )
        if display_stats:
            self._print_dataset_table()
            self._print_image_table()
            self._print_class_table()
        return None
   
    def plot(self,num_samples,seed=None,show_titles=True): 
        """
        Randomly display images from the dataset.
        Parameters :
        num_samples : int
            Number of images to display
        seed : int
            Random seed.
        show_title : bool
            whetther to show title or not
        
        Returns :
            None
        """
        if not isinstance(num_samples,int):
            raise TypeError(
                f"'num_samples' must be an int, got {type(num_samples).__name__}"
            )
        if num_samples<=0:
            raise ValueError(
                "'num_samples' must be greater than zero."
            )
        if seed is not None and not isinstance(seed,int):
            raise TypeError(
                f"'seed' must be an int, got {type(seed).__name__}"
            )
        import random 

        # random sample (own generator: the global random state is left untouched)
        image_objects = list(self.image_objects.values())
        if not image_objects:
            print("No images to plot.")
            return None
        num_samples = min(num_samples,len(image_objects))
        sampled_images = random.Random(seed).sample(image_objects,num_samples)

        images=[image.image_path for image in sampled_images]
        if show_titles:

            titles=[]
            for image in sampled_images:
                gt =", ".join(image.labels)
                pred=", ".join(image.predictions)
                titles.append(
                    f"GT : {gt}\nPred : {pred}"
                )
        else:
            titles = None

        cols = math.ceil(math.sqrt(num_samples))
        rows = math.ceil(num_samples / cols)

        image_grid(
            images=images,
            titles=titles,
            rows=rows,
            cols=cols
        )
        return None
    
    def filter(self, level="image", class_name=None, **filters):
        """
        Keep the images whose metrics satisfy every ``<metric>_<op>=value`` filter.

        level : "image" or "class" (``class_name`` is then required)
        filters : e.g. ``accuracy_eq=0``, ``fp_gt=0``, ``precision_le=0.5``
            metric: tp, fp, fn, tn, precision, recall, f1, accuracy
            op    : eq, gt, lt, ge, le
        """
        if level not in ("image", "class"):
            raise ValueError(f"level must be 'image' or 'class', got {level!r}.")
        if level == "class" and class_name not in self.unique_classes:
            raise ValueError(f"class_name must be one of {self.unique_classes} for level='class', got {class_name!r}.")

        valid_metrics = ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "accuracy")
        valid_ops = ("eq", "gt", "lt", "ge", "le")
        for key in filters:
            metric, _, operation = key.rpartition("_")
            if metric not in valid_metrics or operation not in valid_ops:
                raise ValueError(
                    f"Invalid filter '{key}'. Use <metric>_<op> with metric in {valid_metrics} and op in {valid_ops}."
                )

        filtered_images = {}

        for image_path, image in self.image_objects.items():

            if level == "image":
                metrics = image.statistics["image"]
            else:
                metrics = image.statistics["classes"][class_name]

            keep = True

            for key, value in filters.items():

                metric, operation = key.rsplit("_", 1)

                current = metrics[metric]

                if operation == "eq":
                    keep &= (current == value)
                elif operation == "gt":
                    keep &= (current > value)
                elif operation == "lt":
                    keep &= (current < value)
                elif operation == "ge":
                    keep &= (current >= value)
                elif operation == "le":
                    keep &= (current <= value)

            if keep:
                filtered_images[image_path] = image

        return Dataset(
            image_objects=filtered_images,
            unique_classes=self.unique_classes,
            classification_type=self.classification_type,
            num_workers=self.num_workers
        )