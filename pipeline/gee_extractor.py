"""
ROLE A — Geospatial Data Pipeline Lead
Google Earth Engine (GEE) Sentinel-2 Extraction Pipeline

Handles authentication, Sentinel-2 L2A composite generation, cloud masking,
GeoTIFF export, and endmember spectral signature sampling for the
Bannerghatta ESZ Area of Interest.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import ee
    import geemap
except ImportError:
    ee = None
    geemap = None

try:
    import rasterio
    from rasterio.transform import from_bounds
except ImportError:
    rasterio = None

from dotenv import load_dotenv

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    AOI_COORDINATES, AOI_BOUNDS, GEE_COLLECTION, GEE_CLOUD_COVER_MAX,
    SENTINEL2_BANDS, ENDMEMBER_SAMPLE_LOCATIONS, REFERENCE_ENDMEMBERS,
    RAW_DIR, NUM_BANDS,
)

logger = logging.getLogger(__name__)


class GEEExtractor:
    """Google Earth Engine Sentinel-2 data extraction pipeline.

    Manages the complete workflow for acquiring, filtering, and exporting
    Sentinel-2 Level-2A surface reflectance imagery for the Bannerghatta ESZ.

    Attributes:
        aoi: Earth Engine Geometry defining the Area of Interest.
        is_authenticated: Whether GEE authentication has succeeded.
    """

    def __init__(self) -> None:
        """Initialize the GEE extractor with AOI geometry."""
        self.is_authenticated: bool = False
        self.aoi: Optional[object] = None
        self._endmember_cache: Optional[np.ndarray] = None
        logger.info("GEEExtractor initialized.")

    def authenticate(self) -> None:
        """Authenticate with Google Earth Engine using service account credentials.

        Loads credentials from .env file and initializes the Earth Engine API.
        Falls back to default credentials if service account is not configured.

        Raises:
            RuntimeError: If the earthengine-api package is not installed.
            ee.EEException: If authentication fails with the provided credentials.
        """
        if ee is None:
            raise RuntimeError(
                "earthengine-api is not installed. "
                "Install it with: pip install earthengine-api"
            )

        load_dotenv()
        service_account = os.getenv("GEE_SERVICE_ACCOUNT")
        key_file = os.getenv("GEE_KEY_FILE")
        project_id = os.getenv("GEE_PROJECT")

        try:
            if service_account and key_file and os.path.exists(key_file):
                credentials = ee.ServiceAccountCredentials(service_account, key_file)
                ee.Initialize(credentials, project=project_id)
                logger.info("GEE authenticated via service account: %s", service_account)
            else:
                ee.Authenticate()
                ee.Initialize(project=project_id)
                logger.info("GEE authenticated via default credentials.")

            self.aoi = ee.Geometry.Polygon([AOI_COORDINATES])
            self.is_authenticated = True
            logger.info("AOI polygon defined with %d vertices.", len(AOI_COORDINATES))
        except Exception as exc:
            logger.error("GEE authentication failed: %s", exc)
            raise

    def _apply_cloud_mask(self, image: "ee.Image") -> "ee.Image":
        """Apply SCL-based cloud masking to a Sentinel-2 image.

        Uses the Scene Classification Layer (SCL) to mask out cloud pixels,
        cloud shadows, and snow/ice. Retains vegetation, bare soil, water,
        and built-up surfaces.

        Args:
            image: A Sentinel-2 L2A ee.Image containing the SCL band.

        Returns:
            The input image with cloud-affected pixels masked out.
        """
        scl = image.select("SCL")
        clear_mask = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
        return image.updateMask(clear_mask)

    def get_sentinel2_composite(self, year: int, month: int) -> "ee.Image":
        """Generate a cloud-masked median composite for a given month and year.

        Args:
            year: The target year (e.g., 2021 or 2026).
            month: The target month (1-12).

        Returns:
            An ee.Image median composite clipped to the AOI with selected bands.

        Raises:
            RuntimeError: If not authenticated with GEE.
            ValueError: If the filtered collection is empty.
        """
        if not self.is_authenticated:
            raise RuntimeError("GEE not authenticated. Call authenticate() first.")

        start_date = f"{year}-{month:02d}-01"
        end_date = f"{year + 1}-01-01" if month == 12 else f"{year}-{month + 1:02d}-01"

        logger.info("Filtering Sentinel-2: %s to %s (cloud<%d%%)",
                     start_date, end_date, GEE_CLOUD_COVER_MAX)

        collection = (
            ee.ImageCollection(GEE_COLLECTION)
            .filterBounds(self.aoi)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", GEE_CLOUD_COVER_MAX))
            .map(self._apply_cloud_mask)
            .select(SENTINEL2_BANDS)
        )

        size = collection.size().getInfo()
        if size == 0:
            raise ValueError(
                f"No Sentinel-2 images found for {start_date} to {end_date} "
                f"with cloud cover < {GEE_CLOUD_COVER_MAX}%."
            )

        logger.info("Found %d images. Computing median composite.", size)
        return collection.median().clip(self.aoi)

    def export_to_tiff(self, image: "ee.Image", filename: str) -> None:
        """Export an Earth Engine image as a GeoTIFF to data/raw/.

        Args:
            image: The ee.Image to export.
            filename: Output filename (e.g., 'sentinel2_2021.tif').

        Raises:
            RuntimeError: If geemap is not installed or export fails.
        """
        if geemap is None:
            raise RuntimeError("geemap is not installed.")

        output_path = RAW_DIR / filename
        logger.info("Exporting image to: %s", output_path)

        try:
            geemap.ee_export_image(
                image, filename=str(output_path), scale=10,
                region=self.aoi, file_per_band=False,
            )
            logger.info("Export complete: %s", output_path)
        except Exception as exc:
            logger.error("GeoTIFF export failed: %s", exc)
            raise

    def get_endmember_signatures(self) -> np.ndarray:
        """Sample pure-pixel endmember spectral signatures from the AOI.

        Returns:
            A numpy array of shape (3, 10) containing spectral signatures
            for [Concrete, Canopy, Soil] across 10 Sentinel-2 bands.
        """
        if self._endmember_cache is not None:
            logger.info("Returning cached endmember signatures.")
            return self._endmember_cache

        if not self.is_authenticated:
            logger.warning("GEE not authenticated. Using reference endmembers.")
            self._endmember_cache = REFERENCE_ENDMEMBERS.copy()
            return self._endmember_cache

        try:
            composite = self.get_sentinel2_composite(2026, 1)
            endmembers = []
            for idx, (name, loc) in enumerate(ENDMEMBER_SAMPLE_LOCATIONS.items()):
                point = ee.Geometry.Point([loc["lon"], loc["lat"]])
                sample = composite.reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=point.buffer(30), scale=10, maxPixels=100,
                )
                values = sample.getInfo()
                signature = np.array(
                    [values.get(band, 0.0) for band in SENTINEL2_BANDS],
                    dtype=np.float64,
                )
                if np.all(signature == 0):
                    logger.warning("Zero signature for '%s'. Using reference.", name)
                    signature = REFERENCE_ENDMEMBERS[idx].copy()

                endmembers.append(signature)
                logger.info("Endmember '%s': mean reflectance = %.1f",
                            name, np.mean(signature))

            self._endmember_cache = np.array(endmembers, dtype=np.float64)
        except Exception as exc:
            logger.warning("GEE sampling failed (%s). Using reference.", exc)
            self._endmember_cache = REFERENCE_ENDMEMBERS.copy()

        logger.info("Endmember matrix shape: %s", self._endmember_cache.shape)
        return self._endmember_cache

    def load_tiff_as_array(self, filepath: str) -> np.ndarray:
        """Load a GeoTIFF file as a numpy array.

        Args:
            filepath: Path to the GeoTIFF file.

        Returns:
            A numpy array of shape (bands, rows, cols) with float64 dtype.

        Raises:
            FileNotFoundError: If the specified file does not exist.
            RuntimeError: If rasterio is not installed.
        """
        if rasterio is None:
            raise RuntimeError("rasterio is not installed.")

        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"GeoTIFF not found: {filepath}")

        logger.info("Loading GeoTIFF: %s", filepath)
        with rasterio.open(filepath) as src:
            array = src.read().astype(np.float64)
            logger.info("Loaded shape: %s, CRS: %s", array.shape, src.crs)
        return array

    def get_tiff_metadata(self, filepath: str) -> dict:
        """Extract geospatial metadata from a GeoTIFF file.

        Args:
            filepath: Path to the GeoTIFF file.

        Returns:
            Dict with CRS, transform, bounds, width, height, band count.
        """
        if rasterio is None:
            raise RuntimeError("rasterio is not installed.")

        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"GeoTIFF not found: {filepath}")

        with rasterio.open(filepath) as src:
            return {
                "crs": str(src.crs), "transform": src.transform,
                "bounds": src.bounds, "width": src.width,
                "height": src.height, "count": src.count,
                "dtype": str(src.dtypes[0]),
            }

    def generate_synthetic_image(
        self, rows: int = 100, cols: int = 100, seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a synthetic Sentinel-2-like image for testing.

        Creates a synthetic multi-band image by randomly mixing endmember
        signatures with known fractional abundances.

        Args:
            rows: Number of pixel rows.
            cols: Number of pixel columns.
            seed: Random seed for reproducibility.

        Returns:
            Tuple of (image_array shape (10,rows,cols), true_fractions shape (3,rows,cols)).
        """
        rng = np.random.default_rng(seed)
        endmember_matrix = REFERENCE_ENDMEMBERS.T  # (10, 3)

        raw_fractions = rng.dirichlet(alpha=[1.0, 1.0, 1.0], size=rows * cols)
        true_fractions = raw_fractions.T.reshape(3, rows, cols)

        image_flat = endmember_matrix @ raw_fractions.T  # (10, N)
        noise = rng.normal(0, 20, size=image_flat.shape)
        image_flat = np.clip(image_flat + noise, 0, None)
        image_array = image_flat.reshape(NUM_BANDS, rows, cols)

        logger.info("Generated synthetic image: %s", image_array.shape)
        return image_array, true_fractions

    def save_synthetic_tiff(self, image_array: np.ndarray, filepath: str) -> None:
        """Save a synthetic image array as a GeoTIFF with AOI-based georeference.

        Args:
            image_array: Array of shape (bands, rows, cols).
            filepath: Output file path.
        """
        if rasterio is None:
            raise RuntimeError("rasterio is not installed.")

        bands, rows, cols = image_array.shape
        transform = from_bounds(
            AOI_BOUNDS["west"], AOI_BOUNDS["south"],
            AOI_BOUNDS["east"], AOI_BOUNDS["north"], cols, rows,
        )

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with rasterio.open(
            filepath, "w", driver="GTiff", height=rows, width=cols,
            count=bands, dtype="float64", crs="EPSG:4326", transform=transform,
        ) as dst:
            dst.write(image_array)

        logger.info("Saved synthetic GeoTIFF: %s", filepath)
