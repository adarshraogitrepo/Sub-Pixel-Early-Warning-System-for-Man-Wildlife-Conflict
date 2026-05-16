"""
ROLE B — Core Algorithm Engineer
Linear Spectral Mixture Analysis (LSMA) Unmixing Engine

Implements the NNLS-based spectral unmixing algorithm that decomposes each
pixel into fractional abundances of Concrete, Canopy, and Soil endmembers.
"""

import logging
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import nnls
from tqdm import tqdm

logger = logging.getLogger(__name__)


def unmix_pixel(pixel: np.ndarray, endmembers: np.ndarray) -> np.ndarray:
    """Unmix a single pixel into fractional abundances using NNLS.

    Solves: r = E · f + ε where E is the endmember matrix (10, 3),
    r is the pixel vector (10,), and f is the fraction vector (3,).

    Args:
        pixel: Observed reflectance vector, shape (10,).
        endmembers: Endmember matrix, shape (10, 3) — columns are
            [Concrete, Canopy, Soil] spectral signatures.

    Returns:
        Fractional abundance vector, shape (3,), non-negative and
        normalized to sum to 1.0. Order: [concrete, canopy, soil].
    """
    fractions, _ = nnls(endmembers, pixel)

    # Sum-to-one normalization
    total = np.sum(fractions)
    if total > 0:
        fractions = fractions / total
    else:
        # Edge case: all-zero pixel, assign equal fractions
        fractions = np.ones(endmembers.shape[1]) / endmembers.shape[1]

    return fractions


def unmix_image(image_array: np.ndarray, endmembers: np.ndarray) -> np.ndarray:
    """Unmix an entire image into fractional abundance maps.

    Reshapes the image to process each pixel individually through NNLS,
    with a tqdm progress bar for monitoring.

    Args:
        image_array: Multi-band image, shape (bands, rows, cols).
        endmembers: Endmember matrix, shape (bands, num_endmembers).
            For this project: (10, 3).

    Returns:
        Fractional abundance cube, shape (num_endmembers, rows, cols).
        For this project: (3, rows, cols) — [concrete, canopy, soil].
    """
    bands, rows, cols = image_array.shape
    num_endmembers = endmembers.shape[1]
    total_pixels = rows * cols

    logger.info(
        "Unmixing image: %d bands × %d rows × %d cols = %d pixels",
        bands, rows, cols, total_pixels,
    )

    # Reshape to (bands, N) for pixel-wise processing
    pixels = image_array.reshape(bands, total_pixels)  # (10, N)
    fractions = np.zeros((num_endmembers, total_pixels), dtype=np.float64)

    for i in tqdm(range(total_pixels), desc="NNLS Unmixing", unit="px"):
        fractions[:, i] = unmix_pixel(pixels[:, i], endmembers)

    # Log per-band RMSE
    reconstructed = endmembers @ fractions  # (10, N)
    residuals = pixels - reconstructed
    band_rmse = np.sqrt(np.mean(residuals ** 2, axis=1))
    for b in range(bands):
        logger.info("Band %d RMSE: %.4f", b, band_rmse[b])
    logger.info("Mean RMSE across all bands: %.4f", np.mean(band_rmse))

    return fractions.reshape(num_endmembers, rows, cols)


def compute_rmse(
    image_array: np.ndarray,
    endmembers: np.ndarray,
    fractions: np.ndarray,
) -> float:
    """Compute the reconstruction RMSE for the unmixed image.

    Reconstructs the image from endmembers and fractions, then computes
    the root mean squared error against the original image.

    Args:
        image_array: Original image, shape (bands, rows, cols).
        endmembers: Endmember matrix, shape (bands, num_endmembers).
        fractions: Fractional abundance cube, shape (num_endmembers, rows, cols).

    Returns:
        Mean RMSE across all pixels and bands (scalar float).
    """
    bands, rows, cols = image_array.shape
    num_endmembers = fractions.shape[0]

    pixels = image_array.reshape(bands, rows * cols)
    frac_flat = fractions.reshape(num_endmembers, rows * cols)

    reconstructed = endmembers @ frac_flat  # (bands, N)
    residuals = pixels - reconstructed
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    logger.info("Reconstruction RMSE: %.6f", rmse)
    return rmse


class LSMAEngine:
    """Linear Spectral Mixture Analysis engine.

    Wraps the NNLS unmixing algorithm into a scikit-learn-style interface
    with fit_transform, accessor methods, and quality metrics.

    Attributes:
        endmembers: The endmember spectral signature matrix.
        abundance_maps: The computed fractional abundance cube (after fitting).
        reconstruction_error: The RMSE of the reconstruction (after fitting).
    """

    def __init__(self, endmembers: np.ndarray) -> None:
        """Initialize the LSMA engine with endmember signatures.

        Args:
            endmembers: Endmember matrix, shape (num_endmembers, bands)
                e.g., (3, 10). Will be transposed internally to (bands, 3)
                for the NNLS solver.

        Raises:
            ValueError: If endmembers has wrong number of dimensions.
        """
        if endmembers.ndim != 2:
            raise ValueError(
                f"Endmembers must be 2D array, got {endmembers.ndim}D."
            )

        # Store as (bands, num_endmembers) for NNLS
        if endmembers.shape[0] < endmembers.shape[1]:
            # Already (num_endmembers, bands), transpose
            self._endmembers = endmembers.T.copy()
        else:
            self._endmembers = endmembers.copy()

        self.endmembers: np.ndarray = endmembers.copy()
        self.abundance_maps: Optional[np.ndarray] = None
        self.reconstruction_error: Optional[float] = None
        self._image_array: Optional[np.ndarray] = None

        logger.info(
            "LSMAEngine initialized with endmember matrix shape: %s",
            self._endmembers.shape,
        )

    def fit_transform(self, image_array: np.ndarray) -> np.ndarray:
        """Unmix the image and compute quality metrics.

        Args:
            image_array: Multi-band image, shape (bands, rows, cols).

        Returns:
            Fractional abundance cube, shape (num_endmembers, rows, cols).
        """
        self._image_array = image_array.copy()
        self.abundance_maps = unmix_image(image_array, self._endmembers)
        self.reconstruction_error = compute_rmse(
            image_array, self._endmembers, self.abundance_maps
        )
        logger.info("fit_transform complete. RMSE: %.6f", self.reconstruction_error)
        return self.abundance_maps

    def get_abundance_maps(self) -> np.ndarray:
        """Return the fractional abundance maps from the last fit.

        Returns:
            Fractional abundance cube, shape (num_endmembers, rows, cols).

        Raises:
            RuntimeError: If fit_transform has not been called yet.
        """
        if self.abundance_maps is None:
            raise RuntimeError("No abundance maps. Call fit_transform() first.")
        return self.abundance_maps

    def get_reconstruction_error(self) -> float:
        """Return the reconstruction RMSE from the last fit.

        Returns:
            Mean RMSE across all pixels and bands.

        Raises:
            RuntimeError: If fit_transform has not been called yet.
        """
        if self.reconstruction_error is None:
            raise RuntimeError("No error computed. Call fit_transform() first.")
        return self.reconstruction_error

    def get_fraction_statistics(self) -> dict:
        """Compute summary statistics for each endmember fraction.

        Returns:
            Dict mapping endmember index to {mean, std, min, max} statistics.

        Raises:
            RuntimeError: If fit_transform has not been called yet.
        """
        if self.abundance_maps is None:
            raise RuntimeError("No abundance maps. Call fit_transform() first.")

        stats = {}
        labels = ["concrete", "canopy", "soil"]
        for i in range(self.abundance_maps.shape[0]):
            frac = self.abundance_maps[i]
            label = labels[i] if i < len(labels) else f"endmember_{i}"
            stats[label] = {
                "mean": float(np.mean(frac)),
                "std": float(np.std(frac)),
                "min": float(np.min(frac)),
                "max": float(np.max(frac)),
            }
            logger.info(
                "%s fractions — mean: %.4f, std: %.4f, range: [%.4f, %.4f]",
                label, stats[label]["mean"], stats[label]["std"],
                stats[label]["min"], stats[label]["max"],
            )
        return stats
