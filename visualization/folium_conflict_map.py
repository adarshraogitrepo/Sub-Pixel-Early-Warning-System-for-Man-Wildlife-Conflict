"""
ROLE D — Integration & Visualization Lead
Folium Conflict Map Module

Generates an interactive web map using Folium with layers for the 2026 concrete
fraction abundance, change-detection hotspot outlines, custom markers for
elephant-human conflict incidents, and the ESZ boundary.
"""

import base64
import io
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image
import matplotlib.cm as cm

try:
    import folium
    from branca.element import Template, MacroElement
except ImportError:
    folium = None
    MacroElement = object
    Template = None

try:
    from rasterio.features import shapes
except ImportError:
    shapes = None

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    FOLIUM_MAP_OUTPUT_PATH, FOLIUM_MAP_CENTER, FOLIUM_MAP_ZOOM, AOI_COORDINATES,
)
from pipeline.conflict_geocoder import ConflictEvent

logger = logging.getLogger(__name__)


# Custom MacroElement for injecting the map legend
LEGEND_HTML = """
{% macro html(this, kwargs) %}
<div id="legend-panel" style="
    position: fixed; 
    bottom: 30px; 
    right: 30px; 
    width: 220px; 
    height: 125px; 
    background-color: rgba(10, 13, 18, 0.95); 
    border: 2px solid #00e5cc;
    border-radius: 8px;
    padding: 10px;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: #ffffff;
    z-index: 9999;
    box-shadow: 0 0 15px rgba(0, 229, 204, 0.3);
    pointer-events: auto;
">
    <div style="font-weight: bold; margin-bottom: 6px; color: #00e5cc; border-bottom: 1px solid #00e5cc; padding-bottom: 4px; font-size: 12px;">MAP LEGEND</div>
    <div style="display: flex; align-items: center; margin-bottom: 6px;">
        <div style="width: 20px; height: 12px; background: linear-gradient(to right, black, red, yellow, white); margin-right: 8px; border: 1px solid #555;"></div>
        <span>Concrete Fraction (2026)</span>
    </div>
    <div style="display: flex; align-items: center; margin-bottom: 6px;">
        <div style="width: 20px; height: 12px; background-color: rgba(230, 57, 70, 0.5); border: 1.5px solid #e63946; margin-right: 8px;"></div>
        <span>Hotspots (>10% Growth)</span>
    </div>
    <div style="display: flex; align-items: center; margin-bottom: 6px;">
        <div style="width: 20px; height: 12px; border: 2px dashed #2d6a4f; margin-right: 8px;"></div>
        <span>ESZ Boundary (AOI)</span>
    </div>
    <div style="display: flex; align-items: center;">
        <span style="font-size: 13px; margin-right: 8px; line-height: 12px;">🐘</span>
        <span>Elephant Conflict Event</span>
    </div>
</div>
{% endmacro %}
"""


class MapLegend(MacroElement):
    """Custom Folium Element to render the map legend overlay."""

    def __init__(self) -> None:
        """Initialize the map legend element."""
        super().__init__()
        self._template = Template(LEGEND_HTML)


class FoliumConflictMap:
    """Builder class for the interactive Folium map visualization.

    Attributes:
        concrete_2026: 2026 concrete abundance map (rows, cols).
        hotspot_mask: Hotspot binary mask (rows, cols).
        conflict_events: List of ConflictEvent dataclass objects.
        transform: Rasterio affine transform for mapping lat/lon.
        width: Raster width.
        height: Raster height.
    """

    def __init__(
        self,
        concrete_2026: np.ndarray,
        hotspot_mask: np.ndarray,
        conflict_events: List[ConflictEvent],
        tiff_metadata: dict,
    ) -> None:
        """Initialize the map builder.

        Args:
            concrete_2026: 2026 concrete fraction map of shape (rows, cols).
            hotspot_mask: Hotspot mask of shape (rows, cols).
            conflict_events: List of ConflictEvent records.
            tiff_metadata: Spatial metadata dictionary.
        """
        self.concrete_2026 = concrete_2026
        self.hotspot_mask = hotspot_mask
        self.conflict_events = conflict_events
        self.transform = tiff_metadata["transform"]
        self.width = tiff_metadata["width"]
        self.height = tiff_metadata["height"]

        # Calculate bounding corners [South, West, North, East]
        self.left = self.transform.c
        self.top = self.transform.f
        self.right = self.left + self.width * self.transform.a
        self.bottom = self.top + self.height * self.transform.e

        logger.info(
            "FoliumConflictMap initialized with bounds: S=%f, W=%f, N=%f, E=%f",
            self.bottom, self.left, self.top, self.right,
        )

    def _generate_heatmap_overlay(self) -> str:
        """Render the concrete abundance map to a base64-encoded PNG Data URL.

        Returns:
            String containing the base64 data URI.
        """
        # Apply matplotlib hot colormap
        colormap = cm.get_cmap("hot")
        rgba_image = colormap(self.concrete_2026)  # shape (rows, cols, 4)

        # Modulate alpha based on concrete abundance for glowing effect
        # Set alpha to 0 for very low abundance, rising to 0.75 for high abundance
        rgba_image[:, :, 3] = self.concrete_2026 * 0.75

        # Convert to 8-bit unsigned integer array
        rgba_uint8 = (rgba_image * 255).astype(np.uint8)

        # Save to memory buffer
        img = Image.fromarray(rgba_uint8)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
        
        return f"data:image/png;base64,{img_str}"

    def build_map(self, filepath: Optional[str] = None) -> str:
        """Create and save the interactive HTML map.

        Args:
            filepath: Output destination. Defaults to FOLIUM_MAP_OUTPUT_PATH.

        Returns:
            Absolute path to the generated HTML file.

        Raises:
            RuntimeError: If folium package is not installed.
        """
        if folium is None:
            raise RuntimeError("folium is required to generate the interactive map.")

        if filepath is None:
            filepath = str(FOLIUM_MAP_OUTPUT_PATH)

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Create Map centering on ESZ
        m = folium.Map(
            location=FOLIUM_MAP_CENTER,
            zoom_start=FOLIUM_MAP_ZOOM,
            tiles="CartoDB dark_matter",
            control_scale=True,
        )

        # ------------------------------------------------------------
        # Layer 1: Concrete Abundance Heatmap (Image Overlay)
        # ------------------------------------------------------------
        heatmap_url = self._generate_heatmap_overlay()
        # Bounds format: [[south, west], [north, east]]
        bounds = [[self.bottom, self.left], [self.top, self.right]]
        
        folium.raster_layers.ImageOverlay(
            image=heatmap_url,
            bounds=bounds,
            opacity=0.8,
            name="Concrete Abundance (2026)",
            interactive=True,
            cross_origin=False,
            zindex=1,
        ).add_to(m)

        # ------------------------------------------------------------
        # Layer 2: Change Hotspots (GeoJSON Overlay)
        # ------------------------------------------------------------
        if shapes is not None and self.hotspot_mask is not None:
            mask_int = self.hotspot_mask.astype(np.int32)
            geom_gen = shapes(mask_int, mask=(mask_int == 1), transform=self.transform)
            
            features = []
            for geom, val in geom_gen:
                features.append({
                    "type": "Feature",
                    "geometry": geom,
                    "properties": {"type": "hotspot"},
                })

            if features:
                geojson_data = {
                    "type": "FeatureCollection",
                    "features": features,
                }
                folium.GeoJson(
                    geojson_data,
                    name="Encroachment Hotspots (Growth > 10%)",
                    style_function=lambda x: {
                        "fillColor": "#e63946",
                        "color": "#e63946",
                        "weight": 1.5,
                        "fillOpacity": 0.45,
                    },
                ).add_to(m)
                logger.info("Added %d hotspot polygon features to map.", len(features))
        else:
            logger.warning("rasterio.features.shapes not available or hotspot mask empty. Skipping polygons.")

        # ------------------------------------------------------------
        # Layer 3: Elephant Conflict Event Markers
        # ------------------------------------------------------------
        conflict_group = folium.FeatureGroup(name="Elephant Conflict Events (2021-2026)")
        for idx, event in enumerate(self.conflict_events):
            # Safe HTML formatting for popups
            popup_content = (
                f"<div style=\"font-family: 'Space Mono', monospace; font-size: 11px; color: #ffffff; "
                f"background-color: #0d0f12; padding: 10px; border-radius: 6px; width: 220px; "
                f"border: 1px solid #e63946; box-shadow: 0 0 10px rgba(230,57,70,0.2);\">"
                f"<strong style=\"color: #e63946; font-size: 12px;\">🐘 CONFLICT EVENT #{idx+1}</strong><br/>"
                f"<hr style=\"border: 0; border-top: 1px solid #333; margin: 6px 0;\"/>"
                f"<strong>Date:</strong> {event.date}<br/>"
                f"<strong>Location:</strong> {event.location_name}<br/>"
                f"<strong>Details:</strong> {event.description}<br/>"
                f"<div style=\"margin-top: 8px; text-align: right;\">"
                f"<a href=\"{event.source_url}\" target=\"_blank\" style=\"color: #00e5cc; "
                f"text-decoration: none; font-weight: bold;\">Source Report &rarr;</a>"
                f"</div>"
                f"</div>"
            )

            folium.Marker(
                location=[event.lat, event.lon],
                popup=folium.Popup(popup_content, max_width=250),
                icon=folium.DivIcon(
                    html=f'<div style="font-size: 18px; filter: drop-shadow(0 0 3px rgba(0,0,0,0.8));">🐘</div>',
                    icon_size=(20, 20),
                    icon_anchor=(10, 10),
                ),
            ).add_to(conflict_group)
        conflict_group.add_to(m)

        # ------------------------------------------------------------
        # Layer 4: ESZ Boundary (AOI Polygon Outline)
        # ------------------------------------------------------------
        # Convert AOI coords from [lon, lat] to [lat, lon]
        esz_coords = [[lat, lon] for [lon, lat] in AOI_COORDINATES]
        folium.Polygon(
            locations=esz_coords,
            color="#2d6a4f",
            weight=2.5,
            fill=False,
            dash_array="6, 6",
            name="ESZ Study Boundary (AOI)",
            tooltip="Bannerghatta ESZ Boundary",
        ).add_to(m)

        # Add Layer Control
        folium.LayerControl(position="topright").add_to(m)

        # Add Legend
        legend = MapLegend()
        m.add_child(legend)

        # Save HTML
        m.save(str(filepath))
        logger.info("Folium interactive conflict map saved to %s", filepath)
        
        return str(filepath)
