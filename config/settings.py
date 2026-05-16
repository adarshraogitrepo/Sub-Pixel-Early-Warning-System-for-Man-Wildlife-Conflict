"""
Bannerghatta ESZ — Sub-Pixel Early Warning System
Configuration & Constants

All project-wide constants: AOI coordinates, date ranges, Sentinel-2 band
definitions, endmember spectral signatures, and file paths.
"""

import os
from pathlib import Path

import numpy as np

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
VALIDATION_DIR = PROJECT_ROOT / "validation"

# Ensure directories exist at import time
for _dir in [RAW_DIR, PROCESSED_DIR, DASHBOARD_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# GOOGLE EARTH ENGINE CONFIGURATION
# ============================================================

GEE_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
GEE_CLOUD_COVER_MAX = 10  # percent

# ============================================================
# AREA OF INTEREST (AOI) — Bannerghatta ESZ, Bengaluru South
# ============================================================
# Approximate bounding polygon for the Bannerghatta Eco-Sensitive Zone
# Coordinates: [longitude, latitude] pairs forming a closed polygon
AOI_COORDINATES = [
    [77.45, 12.80],
    [77.65, 12.80],
    [77.65, 12.95],
    [77.45, 12.95],
    [77.45, 12.80],  # close the polygon
]

# Bounding box for quick reference
AOI_BOUNDS = {
    "west": 77.45,
    "south": 12.80,
    "east": 77.65,
    "north": 12.95,
}

# AOI area in square kilometers (approximate)
AOI_AREA_KM2 = 82.0

# ============================================================
# TEMPORAL CONFIGURATION
# ============================================================

ANALYSIS_PERIODS = {
    "period_1": {"year": 2021, "month": 1, "label": "January 2021"},
    "period_2": {"year": 2026, "month": 1, "label": "January 2026"},
}

# ============================================================
# SENTINEL-2 BAND CONFIGURATION
# ============================================================
# 10 spectral bands selected for LSMA analysis
# Mix of 10m, 20m, and SWIR bands for optimal material discrimination

SENTINEL2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

BAND_METADATA = {
    "B2":  {"name": "Blue",         "wavelength_nm": 490,  "resolution_m": 10},
    "B3":  {"name": "Green",        "wavelength_nm": 560,  "resolution_m": 10},
    "B4":  {"name": "Red",          "wavelength_nm": 665,  "resolution_m": 10},
    "B5":  {"name": "Red Edge 1",   "wavelength_nm": 705,  "resolution_m": 20},
    "B6":  {"name": "Red Edge 2",   "wavelength_nm": 740,  "resolution_m": 20},
    "B7":  {"name": "Red Edge 3",   "wavelength_nm": 783,  "resolution_m": 20},
    "B8":  {"name": "NIR",          "wavelength_nm": 842,  "resolution_m": 10},
    "B8A": {"name": "Narrow NIR",   "wavelength_nm": 865,  "resolution_m": 20},
    "B11": {"name": "SWIR 1",       "wavelength_nm": 1610, "resolution_m": 20},
    "B12": {"name": "SWIR 2",       "wavelength_nm": 2190, "resolution_m": 20},
}

BAND_NAMES = [BAND_METADATA[b]["name"] for b in SENTINEL2_BANDS]
BAND_WAVELENGTHS = [BAND_METADATA[b]["wavelength_nm"] for b in SENTINEL2_BANDS]
NUM_BANDS = len(SENTINEL2_BANDS)

# ============================================================
# ENDMEMBER CONFIGURATION
# ============================================================
# Pure pixel sampling locations within the Bannerghatta ESZ AOI

ENDMEMBER_CLASSES = ["Concrete", "Canopy", "Soil"]
NUM_ENDMEMBERS = len(ENDMEMBER_CLASSES)

ENDMEMBER_SAMPLE_LOCATIONS = {
    "concrete": {
        "description": "Urban area near Bannerghatta Road",
        "lon": 77.60,
        "lat": 12.87,
    },
    "canopy": {
        "description": "Deep forest interior, Bannerghatta National Park",
        "lon": 77.52,
        "lat": 12.88,
    },
    "soil": {
        "description": "Dry agricultural patch",
        "lon": 77.58,
        "lat": 12.83,
    },
}

# Reference endmember spectral signatures (10 bands each)
# These are typical Sentinel-2 L2A surface reflectance values (scaled 0–10000)
# Used as fallback when GEE sampling is unavailable
# Rows: [Concrete, Canopy, Soil], Columns: [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12]
REFERENCE_ENDMEMBERS = np.array([
    # Concrete: high visible reflectance, moderate NIR, high SWIR
    [1200, 1350, 1500, 1600, 1700, 1750, 1800, 1850, 2200, 2000],
    # Canopy: low visible (absorbs), very high NIR (cell scattering), low SWIR
    [300,  500,  250,  700,  2800, 3200, 3500, 3400, 800,  400],
    # Soil: moderate visible, rising with wavelength, moderate NIR, high SWIR
    [800,  1000, 1300, 1500, 1600, 1650, 1700, 1750, 2400, 2100],
], dtype=np.float64)

# ============================================================
# LSMA ALGORITHM PARAMETERS
# ============================================================

# Sum-to-one constraint: normalize fractions after NNLS
LSMA_SUM_TO_ONE = True

# Minimum RMSE threshold for flagging unreliable pixels
LSMA_RMSE_THRESHOLD = 0.15

# ============================================================
# CHANGE DETECTION PARAMETERS
# ============================================================

# Concrete growth threshold for hotspot flagging
CHANGE_CONCRETE_THRESHOLD = 0.10  # >10% concrete growth = hotspot

# Number of top hotspot pixels to report
CHANGE_TOP_HOTSPOTS = 20

# ============================================================
# CONFLICT EVENT CONFIGURATION
# ============================================================

CONFLICT_GEOJSON_PATH = DATA_DIR / "conflict_events.geojson"

# Known conflict-prone villages in the Bannerghatta peri-urban zone
CONFLICT_VILLAGES = {
    "Shivanahalli":    {"lon": 77.487, "lat": 12.843},
    "Ragihalli":       {"lon": 77.511, "lat": 12.831},
    "Harohalli":       {"lon": 77.601, "lat": 12.757},
    "Kanakapura Road": {"lon": 77.520, "lat": 12.790},
}

# ============================================================
# VISUALIZATION PARAMETERS
# ============================================================

HEATMAP_OUTPUT_PATH = PROCESSED_DIR / "final_heatmap.png"
HEATMAP_DPI = 300

FOLIUM_MAP_OUTPUT_PATH = DASHBOARD_DIR / "conflict_map.html"
FOLIUM_MAP_CENTER = [12.875, 77.55]
FOLIUM_MAP_ZOOM = 13

VALIDATION_REPORT_PATH = PROCESSED_DIR / "validation_report.png"

# ============================================================
# LOGGING CONFIGURATION
# ============================================================

LOG_FILE = PROJECT_ROOT / "pipeline.log"
LOG_FORMAT = "%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# ============================================================
# OUTPUT FILE PATHS
# ============================================================

OUTPUT_FILES = {
    "tiff_2021": RAW_DIR / "sentinel2_2021.tif",
    "tiff_2026": RAW_DIR / "sentinel2_2026.tif",
    "fractions_2021": PROCESSED_DIR / "fractions_2021.npy",
    "fractions_2026": PROCESSED_DIR / "fractions_2026.npy",
    "change_matrix": PROCESSED_DIR / "change_matrix.npy",
    "heatmap": HEATMAP_OUTPUT_PATH,
    "conflict_geojson": CONFLICT_GEOJSON_PATH,
    "folium_map": FOLIUM_MAP_OUTPUT_PATH,
    "validation_report": VALIDATION_REPORT_PATH,
}
