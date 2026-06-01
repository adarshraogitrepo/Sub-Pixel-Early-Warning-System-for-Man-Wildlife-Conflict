"""
ROLE D — Integration & Visualization Lead
Heatmap Plotter Module

Generates a high-quality 4-panel diagnostic figure visualizing 2021 and 2026
concrete fractions, multi-temporal delta change, and a hotspot overlay
correlated with documented elephant-human conflict events.
"""

import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import HEATMAP_OUTPUT_PATH, HEATMAP_DPI
from pipeline.conflict_geocoder import ConflictEvent

logger = logging.getLogger(__name__)


class HeatmapPlotter:
    """Diagnostic plot generator for sub-pixel encroachment analysis.

    Attributes:
        fractions_2021: 2021 fractional abundance cube (3, rows, cols).
        fractions_2026: 2026 fractional abundance cube (3, rows, cols).
        change_matrix: Difference matrix (3, rows, cols).
        hotspot_mask: Binary matrix (rows, cols) indicating high concrete growth.
        conflict_events: List of ConflictEvent dataclass objects.
        transform: Rasterio affine transform for mapping lat/lon.
        width: Raster width.
        height: Raster height.
    """

    def __init__(
        self,
        fractions_2021: np.ndarray,
        fractions_2026: np.ndarray,
        change_matrix: np.ndarray,
        hotspot_mask: np.ndarray,
        conflict_events: List[ConflictEvent],
        tiff_metadata: dict,
    ) -> None:
        """Initialize the plotter.

        Args:
            fractions_2021: 2021 fractional abundance cube of shape (3, rows, cols).
            fractions_2026: 2026 fractional abundance cube of shape (3, rows, cols).
            change_matrix: Change matrix (2026 - 2021) of shape (3, rows, cols).
            hotspot_mask: Binary hotspot mask of shape (rows, cols).
            conflict_events: List of elephant-human conflict incidents.
            tiff_metadata: GeoTIFF spatial metadata dictionary.
        """
        self.fractions_2021 = fractions_2021
        self.fractions_2026 = fractions_2026
        self.change_matrix = change_matrix
        self.hotspot_mask = hotspot_mask
        self.conflict_events = conflict_events
        self.transform = tiff_metadata["transform"]
        self.width = tiff_metadata["width"]
        self.height = tiff_metadata["height"]

        # Calculate coordinate extent [left, right, bottom, top]
        self.left = self.transform.c
        self.top = self.transform.f
        self.right = self.left + self.width * self.transform.a
        self.bottom = self.top + self.height * self.transform.e
        self.extent = [self.left, self.right, self.bottom, self.top]

        logger.info(
            "HeatmapPlotter initialized with extent: L=%f, R=%f, B=%f, T=%f",
            self.left, self.right, self.bottom, self.top,
        )

    def plot(self, filepath: Optional[str] = None) -> str:
        """Generate and save the 4-panel diagnostic heatmap figure.

        Args:
            filepath: Target output path. Defaults to HEATMAP_OUTPUT_PATH.

        Returns:
            Absolute path to the saved PNG image.
        """
        if filepath is None:
            filepath = str(HEATMAP_OUTPUT_PATH)

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Apply dark theme
        plt.style.use("dark_background")
        fig, axs = plt.subplots(2, 2, figsize=(14, 12))
        
        # Concrete fractions (layer 0)
        concrete_2021 = self.fractions_2021[0, :, :]
        concrete_2026 = self.fractions_2026[0, :, :]
        concrete_change = self.change_matrix[0, :, :]

        # ------------------------------------------------------------
        # PANEL 1: Concrete Abundance 2021
        # ------------------------------------------------------------
        ax1 = axs[0, 0]
        im1 = ax1.imshow(concrete_2021, cmap="hot", extent=self.extent, vmin=0, vmax=1)
        ax1.set_title("Concrete Fraction — Jan 2021", fontsize=12, pad=10, color="#00e5cc")
        fig.colorbar(im1, ax=ax1, label="Fractional Abundance (0 - 1)")

        # ------------------------------------------------------------
        # PANEL 2: Concrete Abundance 2026
        # ------------------------------------------------------------
        ax2 = axs[0, 1]
        im2 = ax2.imshow(concrete_2026, cmap="hot", extent=self.extent, vmin=0, vmax=1)
        ax2.set_title("Concrete Fraction — Jan 2026", fontsize=12, pad=10, color="#00e5cc")
        fig.colorbar(im2, ax=ax2, label="Fractional Abundance (0 - 1)")

        # ------------------------------------------------------------
        # PANEL 3: Change Detection Delta (2026 - 2021)
        # ------------------------------------------------------------
        ax3 = axs[1, 0]
        # Diverging colormap, positive is red (encroachment), negative is green (revegetation)
        im3 = ax3.imshow(concrete_change, cmap="RdYlGn_r", extent=self.extent, vmin=-0.5, vmax=0.5)
        ax3.set_title("Concrete Growth (2026 − 2021)", fontsize=12, pad=10, color="#f5a623")
        fig.colorbar(im3, ax=ax3, label="Delta Abundance (Negative = Loss, Positive = Gain)")

        # ------------------------------------------------------------
        # PANEL 4: Hotspots & Conflict Overlay
        # ------------------------------------------------------------
        ax4 = axs[1, 1]
        # Display the hotspot mask as a semi-transparent red layer
        masked_hotspots = np.where(self.hotspot_mask, 1.0, np.nan)
        ax4.imshow(concrete_2026, cmap="gray", extent=self.extent, alpha=0.3)
        im4 = ax4.imshow(masked_hotspots, cmap="Reds", extent=self.extent, vmin=0, vmax=1, alpha=0.8)
        
        # Plot elephant conflict events as scatter plots
        conflict_lons = [e.lon for e in self.conflict_events]
        conflict_lats = [e.lat for e in self.conflict_events]
        sc = ax4.scatter(
            conflict_lons, conflict_lats, color="#e63946", edgecolor="white",
            s=40, marker="o", label="Elephant Conflict Incident (2021-2026)",
            linewidths=0.8, alpha=0.9
        )
        
        ax4.set_title("Encroachment Hotspots & Conflict Overlay", fontsize=12, pad=10, color="#e63946")
        ax4.legend(loc="upper right", framealpha=0.6, fontsize=9)
        # Placeholder colorbar to maintain grid sizing
        fig.colorbar(im4, ax=ax4, label="Encroachment Hotspots (Concrete Growth > 10%)")

        # Set axes labels and configure styling for all subplots
        for ax in axs.flat:
            ax.set_xlabel("Longitude (E)", fontsize=9, labelpad=5)
            ax.set_ylabel("Latitude (N)", fontsize=9, labelpad=5)
            ax.grid(True, color="#222222", linestyle="--", linewidth=0.5)
            ax.tick_params(colors="#aaaaaa", labelsize=8)
            # Ensure coordinates fit nicely within boundaries
            ax.set_xlim(self.left, self.right)
            ax.set_ylim(self.bottom, self.top)

        plt.suptitle(
            "SUB-PIXEL ENCROACHMENT ANALYSIS & MAN-WILDLIFE CONFLICT\n"
            "Bannerghatta National Park Eco-Sensitive Zone (ESZ), Karnataka, India",
            fontsize=14, fontweight="bold", y=0.97, color="white"
        )
        
        fig.tight_layout(rect=[0, 0.02, 1, 0.94])
        plt.savefig(filepath, dpi=HEATMAP_DPI)
        plt.close()

        logger.info("4-panel diagnostic heatmap saved to %s", filepath)
        return str(filepath)
