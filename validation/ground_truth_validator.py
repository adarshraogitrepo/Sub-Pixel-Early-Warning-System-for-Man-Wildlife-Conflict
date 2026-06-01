"""
ROLE C — Testing & Validation Lead
Ground-Truth Validation Module

Cross-references the model's computed concrete-abundance hotspots against
manually verified ground-truth GPS coordinates from Google Earth.
Computes Precision, Recall, and F1-score, and generates a confusion matrix.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import numpy as np
import matplotlib.pyplot as plt

try:
    import rasterio
except ImportError:
    rasterio = None

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    PROCESSED_DIR, VALIDATION_REPORT_PATH, OUTPUT_FILES,
)

logger = logging.getLogger(__name__)


class GroundTruthValidator:
    """Validator that compares model hotspots against ground-truth coordinates.

    Attributes:
        concrete_fractions: 2D array of computed concrete fractions.
        transform: Rasterio affine transform for mapping lat/lon to pixels.
        width: Raster width.
        height: Raster height.
    """

    def __init__(self, fractions_array: np.ndarray, tiff_metadata: dict) -> None:
        """Initialize the validator.

        Args:
            fractions_array: Fractional abundance cube of shape (3, rows, cols).
            tiff_metadata: Metadata dictionary containing 'transform', 'width', and 'height'.
        """
        self.concrete_fractions = fractions_array[0, :, :]
        self.transform = tiff_metadata["transform"]
        self.width = tiff_metadata["width"]
        self.height = tiff_metadata["height"]
        logger.info(
            "GroundTruthValidator initialized. Concrete fractions shape: %s",
            self.concrete_fractions.shape,
        )

    def load_ground_truth(self, csv_path: str) -> List[Tuple[float, float, int]]:
        """Load ground-truth coordinates from a CSV file.

        Args:
            csv_path: Path to the ground-truth CSV file.

        Returns:
            List of (latitude, longitude, is_encroachment) tuples.

        Raises:
            FileNotFoundError: If the CSV file does not exist.
        """
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Ground truth CSV not found: {csv_path}")

        records = []
        with open(csv_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            # Skip header
            header = lines[0].strip().split(",")
            lat_idx = header.index("latitude")
            lon_idx = header.index("longitude")
            lbl_idx = header.index("is_encroachment")

            for line in lines[1:]:
                if not line.strip():
                    continue
                parts = line.strip().split(",")
                try:
                    lat = float(parts[lat_idx])
                    lon = float(parts[lon_idx])
                    label = int(parts[lbl_idx])
                    records.append((lat, lon, label))
                except (ValueError, IndexError) as exc:
                    logger.warning("Skipping malformed CSV row '%s': %s", line.strip(), exc)

        logger.info("Loaded %d ground-truth records from %s", len(records), csv_path)
        return records

    def evaluate(
        self, csv_path: str, threshold: float = 0.20,
    ) -> Tuple[dict, np.ndarray]:
        """Evaluate hotspot detection performance against ground-truth points.

        Args:
            csv_path: Path to the ground-truth CSV file.
            threshold: Concrete fraction threshold for prediction. Default: 0.20.

        Returns:
            Tuple of:
            - metrics: Dict containing TP, FP, TN, FN, precision, recall, f1_score.
            - confusion_matrix: 2x2 numpy array confusion matrix.
        """
        if rasterio is None:
            raise RuntimeError("rasterio is required for geospatial coordinate extraction.")

        records = self.load_ground_truth(csv_path)
        y_true = []
        y_pred = []
        extracted_fractions = []

        for lat, lon, label in records:
            # Map Lat/Lon to pixel Row/Col
            # rasterio expects x (lon), y (lat)
            row, col = rasterio.transform.rowcol(self.transform, lon, lat)

            # Check boundaries
            if 0 <= row < self.height and 0 <= col < self.width:
                concrete_val = self.concrete_fractions[row, col]
                predicted = 1 if concrete_val > threshold else 0

                y_true.append(label)
                y_pred.append(predicted)
                extracted_fractions.append(concrete_val)
                logger.debug(
                    "Point (%f, %f) -> row=%d, col=%d | Val: %.4f | True: %d | Pred: %d",
                    lat, lon, row, col, concrete_val, label, predicted,
                )
            else:
                logger.warning(
                    "Ground-truth point (%f, %f) is outside image bounds. Skipping.",
                    lat, lon,
                )

        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)

        # Compute confusion matrix elements
        tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))
        fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
        tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
        fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / len(y_true_arr) if len(y_true_arr) > 0 else 0.0

        metrics = {
            "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "precision": precision, "recall": recall, "f1_score": f1,
            "accuracy": accuracy, "total_samples": len(y_true_arr),
        }

        conf_matrix = np.array([[tn, fp], [fn, tp]])

        # Print detailed classification report
        report = (
            f"\n==================================================\n"
            f"          CLASSIFICATION VALIDATION REPORT\n"
            f"          (Hotspot Concrete Threshold: {threshold:.2f})\n"
            f"==================================================\n"
            f"Total Evaluated Samples: {metrics['total_samples']}\n"
            f"True Positives (TP):     {tp}\n"
            f"False Positives (FP):    {fp}\n"
            f"True Negatives (TN):     {tn}\n"
            f"False Negatives (FN):    {fn}\n"
            f"--------------------------------------------------\n"
            f"Accuracy:                {accuracy:.4f} ({accuracy*100:.1f}%)\n"
            f"Precision:               {precision:.4f} ({precision*100:.1f}%)\n"
            f"Recall:                  {recall:.4f} ({recall*100:.1f}%)\n"
            f"F1-Score:                {f1:.4f} ({f1*100:.1f}%)\n"
            f"=================================================="
        )
        print(report)
        logger.info("Validation evaluation completed.")

        return metrics, conf_matrix

    def plot_confusion_matrix(
        self, conf_matrix: np.ndarray, filepath: Optional[str] = None,
    ) -> str:
        """Plot and save a dark-themed confusion matrix.

        Args:
            conf_matrix: 2x2 confusion matrix array [[TN, FP], [FN, TP]].
            filepath: Output path. Defaults to VALIDATION_REPORT_PATH.

        Returns:
            Path to the saved image file.
        """
        if filepath is None:
            filepath = str(VALIDATION_REPORT_PATH)

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        plt.style.use("dark_background")
        fig, ax = plt.subplots(figsize=(6, 5))

        im = ax.imshow(conf_matrix, cmap="YlOrRd", interpolation="nearest")
        fig.colorbar(im, ax=ax, label="Count")

        # Labels, ticks and titles
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Non-Encroached", "Encroached"], fontsize=10)
        ax.set_yticklabels(["Non-Encroached", "Encroached"], fontsize=10)
        ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold", labelpad=10)
        ax.set_ylabel("True Label", fontsize=11, fontweight="bold", labelpad=10)
        ax.set_title("Confusion Matrix — Sub-Pixel Encroachment Validation", fontsize=12, pad=15)

        # Loop over data dimensions and create text annotations
        tn, fp = conf_matrix[0]
        fn, tp = conf_matrix[1]
        
        annotations = [
            [f"TN\n{tn}", f"FP\n{fp}"],
            [f"FN\n{fn}", f"TP\n{tp}"]
        ]

        for i in range(2):
            for j in range(2):
                color = "black" if conf_matrix[i, j] > (conf_matrix.max() / 2) else "white"
                ax.text(
                    j, i, annotations[i][j], ha="center", va="center",
                    color=color, fontsize=12, fontweight="bold",
                )

        fig.tight_layout()
        plt.savefig(filepath, dpi=300)
        plt.close()

        logger.info("Confusion matrix plot saved to %s", filepath)
        return str(filepath)
