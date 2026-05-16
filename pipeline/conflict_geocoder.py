"""
ROLE D — Conflict Geocoder
Elephant-Human Conflict GPS Dataset Builder

Builds and manages a seeded dataset of elephant conflict events in the
Bannerghatta peri-urban zone (2021–2026), exported as GeoJSON.
"""

import json
import logging
from dataclasses import dataclass, asdict, field
from datetime import date
from pathlib import Path
from typing import List, Optional

import numpy as np

try:
    import geopandas as gpd
    from shapely.geometry import Point
except ImportError:
    gpd = None
    Point = None

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import CONFLICT_GEOJSON_PATH, DATA_DIR

logger = logging.getLogger(__name__)


@dataclass
class ConflictEvent:
    """A single elephant-human conflict event record.

    Attributes:
        date: Date of the incident.
        location_name: Human-readable location/village name.
        lat: Latitude (WGS84).
        lon: Longitude (WGS84).
        description: Brief description of the incident.
        source_url: URL of the news report or official record.
    """
    date: str
    location_name: str
    lat: float
    lon: float
    description: str
    source_url: str


# ============================================================
# Seeded conflict events — realistic locations and dates
# ============================================================
SEEDED_EVENTS: List[ConflictEvent] = [
    ConflictEvent(
        date="2021-02-14", location_name="Shivanahalli",
        lat=12.843, lon=77.487,
        description="Elephant herd (4 adults, 2 calves) raided paddy fields at dawn. Approximately 2 acres of standing crop destroyed.",
        source_url="https://timesofindia.indiatimes.com/bannerghatta-elephant-conflict-2021",
    ),
    ConflictEvent(
        date="2021-06-22", location_name="Ragihalli",
        lat=12.831, lon=77.511,
        description="Lone tusker entered Ragihalli village at night, damaged compound walls and a parked auto-rickshaw. No human injuries.",
        source_url="https://deccanherald.com/ragihalli-elephant-incursion-2021",
    ),
    ConflictEvent(
        date="2021-09-08", location_name="Harohalli",
        lat=12.757, lon=77.601,
        description="Three elephants crossed NH-948 near Harohalli. Traffic disrupted for 4 hours. Forest dept deployed team.",
        source_url="https://thehindu.com/harohalli-elephant-crossing-2021",
    ),
    ConflictEvent(
        date="2021-12-03", location_name="Kanakapura Road",
        lat=12.790, lon=77.520,
        description="Elephant spotted near construction site along Kanakapura Road. Workers evacuated. Animal retreated to forest by evening.",
        source_url="https://bangaloremirror.com/kanakapura-elephant-sighting-2021",
    ),
    ConflictEvent(
        date="2022-03-17", location_name="Shivanahalli",
        lat=12.845, lon=77.489,
        description="Repeat crop raid by elephant herd. Banana and coconut plantations damaged across 3 farms.",
        source_url="https://timesofindia.indiatimes.com/shivanahalli-crop-raid-2022",
    ),
    ConflictEvent(
        date="2022-07-29", location_name="Ragihalli",
        lat=12.833, lon=77.509,
        description="Mother elephant and calf found near Ragihalli lake. Forest rangers established perimeter. Safe corridor created.",
        source_url="https://deccanherald.com/ragihalli-elephant-calf-2022",
    ),
    ConflictEvent(
        date="2022-11-11", location_name="Bannerghatta Road",
        lat=12.870, lon=77.597,
        description="Elephant herd blocked traffic on Bannerghatta Main Road for 2 hours during early morning commute.",
        source_url="https://bangaloremirror.com/bannerghatta-road-elephant-2022",
    ),
    ConflictEvent(
        date="2023-01-25", location_name="Harohalli",
        lat=12.760, lon=77.605,
        description="Two elephants damaged farm shed and water tank in Harohalli outskirts. Compensation claim filed.",
        source_url="https://thehindu.com/harohalli-farm-damage-2023",
    ),
    ConflictEvent(
        date="2023-05-14", location_name="Kanakapura Road",
        lat=12.795, lon=77.518,
        description="Elephant footprints found near new residential layout on Kanakapura Road. Forest dept issued advisory.",
        source_url="https://deccanherald.com/kanakapura-elephant-tracks-2023",
    ),
    ConflictEvent(
        date="2023-08-30", location_name="Shivanahalli",
        lat=12.841, lon=77.485,
        description="Night-time crop raid. Electric fence breached by adult tusker. Sugarcane field trampled.",
        source_url="https://timesofindia.indiatimes.com/shivanahalli-fence-breach-2023",
    ),
    ConflictEvent(
        date="2024-02-19", location_name="Ragihalli",
        lat=12.829, lon=77.513,
        description="Herd of 6 elephants entered Ragihalli village. Solar-powered alarm system activated. Elephants redirected.",
        source_url="https://bangaloremirror.com/ragihalli-alarm-system-2024",
    ),
    ConflictEvent(
        date="2024-06-07", location_name="Bannerghatta",
        lat=12.862, lon=77.580,
        description="Juvenile elephant separated from herd near Bannerghatta Biological Park perimeter. Reunited after 8-hour operation.",
        source_url="https://thehindu.com/bannerghatta-juvenile-elephant-2024",
    ),
    ConflictEvent(
        date="2024-10-22", location_name="Harohalli",
        lat=12.755, lon=77.598,
        description="Elephant damaged newly constructed boundary wall of residential plot. Increasing encroachment cited as cause.",
        source_url="https://deccanherald.com/harohalli-wall-damage-2024",
    ),
    ConflictEvent(
        date="2025-04-03", location_name="Kanakapura Road",
        lat=12.788, lon=77.522,
        description="CCTV footage captured elephant crossing through gap in incomplete fencing along Kanakapura stretch.",
        source_url="https://bangaloremirror.com/kanakapura-cctv-elephant-2025",
    ),
    ConflictEvent(
        date="2025-11-18", location_name="Shivanahalli",
        lat=12.847, lon=77.490,
        description="Major crop raid — 5 elephants destroyed ragi and maize across 4 hectares. Largest single incident in 2025.",
        source_url="https://timesofindia.indiatimes.com/shivanahalli-major-raid-2025",
    ),
    ConflictEvent(
        date="2026-01-09", location_name="Ragihalli",
        lat=12.835, lon=77.507,
        description="Elephant herd of 8 spotted within 500m of new apartment complex. Emergency corridor clearing initiated.",
        source_url="https://thehindu.com/ragihalli-apartment-elephants-2026",
    ),
]


class ConflictGeocoder:
    """Elephant-human conflict event dataset manager.

    Manages the conflict event dataset, supports GeoDataFrame conversion,
    and exports to GeoJSON format.

    Attributes:
        events: List of ConflictEvent records.
    """

    def __init__(self) -> None:
        """Initialize with the seeded conflict event dataset."""
        self.events: List[ConflictEvent] = []
        logger.info("ConflictGeocoder initialized.")

    def load_events(self) -> List[ConflictEvent]:
        """Load the seeded conflict event dataset.

        Returns:
            List of ConflictEvent dataclass instances.
        """
        self.events = SEEDED_EVENTS.copy()
        logger.info("Loaded %d conflict events.", len(self.events))
        return self.events

    def to_geodataframe(self) -> "gpd.GeoDataFrame":
        """Convert conflict events to a GeoPandas GeoDataFrame.

        Returns:
            GeoDataFrame with Point geometries and event attributes.

        Raises:
            RuntimeError: If geopandas is not installed.
            RuntimeError: If no events have been loaded.
        """
        if gpd is None:
            raise RuntimeError("geopandas is not installed.")
        if not self.events:
            raise RuntimeError("No events loaded. Call load_events() first.")

        records = []
        for event in self.events:
            records.append({
                "date": event.date,
                "location_name": event.location_name,
                "lat": event.lat,
                "lon": event.lon,
                "description": event.description,
                "source_url": event.source_url,
                "geometry": Point(event.lon, event.lat),
            })

        gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
        logger.info("GeoDataFrame created: %d rows.", len(gdf))
        return gdf

    def export_geojson(self, filepath: Optional[str] = None) -> str:
        """Export conflict events as a GeoJSON FeatureCollection.

        Args:
            filepath: Output path. Defaults to data/conflict_events.geojson.

        Returns:
            Path to the saved GeoJSON file.
        """
        if filepath is None:
            filepath = str(CONFLICT_GEOJSON_PATH)

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        if not self.events:
            self.load_events()

        # Build GeoJSON manually for maximum compatibility
        features = []
        for event in self.events:
            feature = {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [event.lon, event.lat],
                },
                "properties": {
                    "date": event.date,
                    "location_name": event.location_name,
                    "description": event.description,
                    "source_url": event.source_url,
                },
            }
            features.append(feature)

        geojson = {
            "type": "FeatureCollection",
            "features": features,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(geojson, f, indent=2, ensure_ascii=False)

        logger.info("GeoJSON exported: %s (%d features)", filepath, len(features))
        return str(filepath)
