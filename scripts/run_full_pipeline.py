"""
Master Orchestrator — run_full_pipeline.py

Coordinates GEE extraction, spectral unmixing (LSMA), change detection,
conflict analysis, validation, plotting, and dashboard publishing.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np

# Add project root to path for absolute imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    LOG_FILE, LOG_FORMAT, LOG_DATE_FORMAT, OUTPUT_FILES,
    ANALYSIS_PERIODS, CHANGE_CONCRETE_THRESHOLD,
)
from pipeline.gee_extractor import GEEExtractor
from pipeline.lsma_engine import LSMAEngine
from pipeline.change_detection import ChangeDetector
from pipeline.conflict_geocoder import ConflictGeocoder
from validation.ground_truth_validator import GroundTruthValidator
from visualization.heatmap_plotter import HeatmapPlotter
from visualization.folium_conflict_map import FoliumConflictMap


def setup_logging() -> None:
    """Configure double logging to console and logging file."""
    # Ensure parent directory of log file exists
    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logging handlers
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("rasterio").setLevel(logging.WARNING)
    logging.getLogger("ee").setLevel(logging.WARNING)


def run_pipeline(skip_gee: bool, year1: int, year2: int) -> None:
    """Execute the end-to-end processing pipeline.

    Args:
        skip_gee: If True, skips GEE download and relies on cached TIFs.
        year1: Temporal baseline year (e.g., 2021).
        year2: Temporal comparison year (e.g., 2026).
    """
    logger = logging.getLogger("orchestrator")
    logger.info("Initializing Sub-Pixel Early Warning System (EWAS) Pipeline...")
    
    extractor = GEEExtractor()
    
    # ============================================================
    # STAGE 1 & 2: GEE Sourcing (or Fallback / Cache)
    # ============================================================
    tiff_2021_path = Path(OUTPUT_FILES["tiff_2021"])
    tiff_2026_path = Path(OUTPUT_FILES["tiff_2026"])
    
    gee_success = False
    if not skip_gee:
        try:
            logger.info("Connecting to Google Earth Engine...")
            extractor.authenticate()
            gee_success = True
        except Exception as exc:
            logger.warning(
                "GEE connection/authentication failed (%s). "
                "Will attempt to use cached files or generate synthetic data.",
                exc,
            )
            skip_gee = True

    if skip_gee:
        # Check if we have cached TIF files
        if tiff_2021_path.exists() and tiff_2026_path.exists():
            logger.info("Cached GeoTIFF files found in data/raw. Skipping download.")
        else:
            logger.info(
                "Cached GeoTIFFs not found. Generating synthetic Sentinel-2 "
                "imagery for Bannerghatta ESZ..."
            )
            try:
                # Generate 2021 base image
                img_2021, frac_2021 = extractor.generate_synthetic_image(rows=100, cols=100, seed=42)
                extractor.save_synthetic_tiff(img_2021, str(tiff_2021_path))
                
                # Generate 2026 comparison image (with added concrete growth)
                frac_2026 = frac_2021.copy()
                rows, cols = frac_2026.shape[1], frac_2026.shape[2]
                
                # Introduce concrete encroachment hotspots in 2026 (circular zones of concrete growth)
                hotspots = [(30, 30, 8), (45, 60, 10), (70, 20, 6), (80, 75, 9)]
                for r_c, c_c, radius in hotspots:
                    for r in range(rows):
                        for c in range(cols):
                            if (r - r_c)**2 + (c - c_c)**2 <= radius**2:
                                growth = 0.35  # +35% concrete growth
                                old_val = frac_2026[0, r, c]
                                new_val = min(1.0, old_val + growth)
                                frac_2026[0, r, c] = new_val
                                
                                # Re-balance remaining fractions to sum to 1.0
                                sum_other = frac_2026[1, r, c] + frac_2026[2, r, c]
                                if sum_other > 0:
                                    scale = (1.0 - new_val) / sum_other
                                    frac_2026[1, r, c] *= scale
                                    frac_2026[2, r, c] *= scale
                                else:
                                    frac_2026[1, r, c] = 0.0
                                    frac_2026[2, r, c] = 0.0

                # Reconstruct spectral reflectances from simulated fractions
                from config.settings import REFERENCE_ENDMEMBERS
                flat_frac_2026 = frac_2026.reshape(3, rows * cols)
                flat_img_2026 = REFERENCE_ENDMEMBERS.T @ flat_frac_2026
                # Add simulated Gaussian noise
                rng = np.random.default_rng(seed=100)
                noise = rng.normal(0, 15, size=flat_img_2026.shape)
                flat_img_2026 = np.clip(flat_img_2026 + noise, 0, None)
                img_2026 = flat_img_2026.reshape(10, rows, cols)
                
                extractor.save_synthetic_tiff(img_2026, str(tiff_2026_path))
                logger.info("Synthetic GeoTIFF generation completed successfully.")
            except Exception as exc:
                logger.error("Failed to generate synthetic GeoTIFFs: %s", exc)
                sys.exit(1)
    else:
        # Download files via GEE API
        try:
            logger.info("Downloading Sentinel-2 composite for baseline period (%d)...", year1)
            img1 = extractor.get_sentinel2_composite(year1, ANALYSIS_PERIODS["period_1"]["month"])
            extractor.export_to_tiff(img1, tiff_2021_path.name)
            
            logger.info("Downloading Sentinel-2 composite for comparison period (%d)...", year2)
            img2 = extractor.get_sentinel2_composite(year2, ANALYSIS_PERIODS["period_2"]["month"])
            extractor.export_to_tiff(img2, tiff_2026_path.name)
        except Exception as exc:
            logger.error("Earth Engine acquisition failed: %s", exc)
            sys.exit(1)

    # ============================================================
    # STAGE 3 & 4: Load Images & Spectral Signatures
    # ============================================================
    try:
        logger.info("Loading GeoTIFF arrays...")
        arr_2021 = extractor.load_tiff_as_array(str(tiff_2021_path))
        arr_2026 = extractor.load_tiff_as_array(str(tiff_2026_path))
        meta_2026 = extractor.get_tiff_metadata(str(tiff_2026_path))
        
        logger.info("Sampling endmember spectral signatures...")
        endmembers = extractor.get_endmember_signatures()  # shape (3, 10)
    except Exception as exc:
        logger.error("Data load or endmember sampling failed: %s", exc)
        sys.exit(1)

    # ============================================================
    # STAGE 5 & 6: LSMA Engine Spectral Unmixing
    # ============================================================
    try:
        logger.info("Initializing LSMA unmixing solver...")
        lsma = LSMAEngine(endmembers)
        
        logger.info("Unmixing baseline (2021) image array...")
        frac_2021 = lsma.fit_transform(arr_2021)
        np.save(str(OUTPUT_FILES["fractions_2021"]), frac_2021)
        rmse_2021 = lsma.get_reconstruction_error()
        
        logger.info("Unmixing comparison (2026) image array...")
        frac_2026 = lsma.fit_transform(arr_2026)
        np.save(str(OUTPUT_FILES["fractions_2026"]), frac_2026)
        rmse_2026 = lsma.get_reconstruction_error()
        
        logger.info("Unmixing completed. 2021 RMSE: %.5f | 2026 RMSE: %.5f", rmse_2021, rmse_2026)
    except Exception as exc:
        logger.error("Spectral unmixing failed: %s", exc)
        sys.exit(1)

    # ============================================================
    # STAGE 7: Multi-temporal Change Detection
    # ============================================================
    try:
        logger.info("Computing multi-temporal change matrix...")
        detector = ChangeDetector(frac_2021, frac_2026)
        change_matrix = detector.compute_change()
        detector.export_change_raster(str(OUTPUT_FILES["change_matrix"]))
        
        hotspot_mask, top_hotspots = detector.get_hotspots(threshold=CHANGE_CONCRETE_THRESHOLD)
        logger.info("Encroachment change analysis completed. %d hotspots flagged.", np.sum(hotspot_mask))
    except Exception as exc:
        logger.error("Change detection failed: %s", exc)
        sys.exit(1)

    # ============================================================
    # STAGE 8: Conflict Geocoding
    # ============================================================
    try:
        logger.info("Building human-elephant conflict dataset...")
        geocoder = ConflictGeocoder()
        conflict_events = geocoder.load_events()
        geocoder.export_geojson(str(OUTPUT_FILES["conflict_geojson"]))
        logger.info("Exported %d conflict events to GeoJSON.", len(conflict_events))
    except Exception as exc:
        logger.error("Conflict dataset geocoding failed: %s", exc)
        sys.exit(1)

    # ============================================================
    # STAGE 9: Static Diagnostic Heatmaps
    # ============================================================
    try:
        logger.info("Generating static diagnostic heatmaps...")
        plotter = HeatmapPlotter(
            fractions_2021=frac_2021,
            fractions_2026=frac_2026,
            change_matrix=change_matrix,
            hotspot_mask=hotspot_mask,
            conflict_events=conflict_events,
            tiff_metadata=meta_2026,
        )
        heatmap_path = plotter.plot(str(OUTPUT_FILES["heatmap"]))
        logger.info("Heatmap plot saved: %s", heatmap_path)
    except Exception as exc:
        logger.error("Heatmap plot generation failed: %s", exc)
        sys.exit(1)

    # ============================================================
    # STAGE 10: Interactive Folium Map
    # ============================================================
    try:
        logger.info("Generating interactive Folium spatial map...")
        folium_map = FoliumConflictMap(
            concrete_2026=frac_2026[0, :, :],
            hotspot_mask=hotspot_mask,
            conflict_events=conflict_events,
            tiff_metadata=meta_2026,
        )
        map_path = folium_map.build_map(str(OUTPUT_FILES["folium_map"]))
        logger.info("Folium interactive map compiled: %s", map_path)
    except Exception as exc:
        logger.error("Folium map creation failed: %s", exc)
        sys.exit(1)

    # ============================================================
    # STAGE 11: Validation Report
    # ============================================================
    try:
        logger.info("Running ground-truth validation analysis...")
        validator = GroundTruthValidator(frac_2026, meta_2026)
        csv_path = PROJECT_ROOT / "data" / "ground_truth_encroachment.csv"
        
        metrics, conf_matrix = validator.evaluate(str(csv_path), threshold=0.20)
        report_path = validator.plot_confusion_matrix(conf_matrix, str(OUTPUT_FILES["validation_report"]))
        logger.info("Validation confusion matrix saved: %s", report_path)
    except Exception as exc:
        logger.error("Validation validation analysis failed: %s", exc)
        sys.exit(1)

    # ============================================================
    # FINAL SUMMARY REPORT
    # ============================================================
    logger.info(
        f"\n========================================================\n"
        f"        PIPELINE EXECUTION COMPLETE (SUCCESS)\n"
        f"========================================================\n"
        f"  Baseline Composite Year:       {year1}\n"
        f"  Comparison Composite Year:     {year2}\n"
        f"  LSMA unmixed dimensions:       {frac_2026.shape[1]}x{frac_2026.shape[2]} px\n"
        f"  Mean LSMA Reconstruction RMSE: {rmse_2026:.6f}\n"
        f"  Encroachment Hotspots (>10%%): {np.sum(hotspot_mask)} pixels\n"
        f"  Ground-Truth Validation F1:    {metrics['f1_score']:.4f}\n"
        f"  Accuracy:                      {metrics['accuracy']*100:.1f}%%\n"
        f"  Interactive Map:               {OUTPUT_FILES['folium_map']}\n"
        f"  Scientific Dashboard:          {PROJECT_ROOT}/dashboard/index.html\n"
        f"========================================================\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Sub-Pixel Early Warning System Pipeline")
    parser.add_argument(
        "--skip-gee", action="store_true", default=False,
        help="Skip downloading imagery from Google Earth Engine and use cached/synthetic datasets.",
    )
    parser.add_argument(
        "--year1", type=int, default=2021,
        help="Baseline composite year (default: 2021).",
    )
    parser.add_argument(
        "--year2", type=int, default=2026,
        help="Comparison composite year (default: 2026).",
    )
    
    args = parser.parse_args()
    setup_logging()
    
    run_pipeline(skip_gee=args.skip_gee, year1=args.year1, year2=args.year2)
