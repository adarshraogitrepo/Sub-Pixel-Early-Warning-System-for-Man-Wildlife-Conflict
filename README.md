# 🛰️ Bannerghatta ESZ — Sub-Pixel Early Warning System for Man-Wildlife Conflict

> **Linear Spectral Mixture Analysis · Sentinel-2 · 2021–2026**

## 🎯 Project Overview

This project implements a **Sub-Pixel Early Warning System** designed to detect micro-encroachments — narrow roads, boundary walls, farm sheds hidden under canopy — in the **Bannerghatta National Park Eco-Sensitive Zone (ESZ)**, peri-urban Bengaluru, India. The system identifies encroachment **before complete deforestation occurs** and spatially correlates these signals with documented elephant-human conflict events (2021–2026).

### The Core Innovation: Sub-Pixel Analysis

Traditional remote sensing classifies each 10m×10m Sentinel-2 pixel as a single land-cover class ("Forest" or "Urban") — a **Hard Classification** that misses the critical early-warning window. Our approach uses **Linear Spectral Mixture Analysis (LSMA)** to decompose every pixel into fractional abundances of constituent materials:

```
r = E · f + ε

Where:
  r = observed pixel reflectance vector (10 bands)
  E = endmember spectral signature matrix (10 bands × 3 materials)
  f = fractional abundance vector [Concrete, Canopy, Soil]
  ε = residual error
```

A pixel reading `80% Canopy + 20% Concrete` is an **early warning** of encroachment — long before it becomes 100% Urban in hard classification.

### Scientific Foundation

The LSMA algorithm is solved using **Non-Negative Least Squares (NNLS)** from `scipy.optimize.nnls`, ensuring all fractions are ≥ 0. A post-NNLS **sum-to-one normalization** ensures fractions represent a valid probability distribution across the three endmember materials.

**Key Reference:** Settle, J.J. & Drake, N.A. (1993). *Linear mixing and the estimation of ground cover proportions.* International Journal of Remote Sensing, 14(6), 1159–1177.

---

## 🔧 Prerequisites

1. **Python 3.10+** (tested on 3.10, 3.11, 3.12)
2. **Google Earth Engine Account** with a registered Cloud Project
3. **GEE Service Account** with a downloaded JSON key file
4. **Internet connection** for initial Sentinel-2 data download from GEE

---

## 📦 Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd bannerghatta_ewas

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Authenticate Earth Engine (one-time)
earthengine authenticate
```

---

## 🔑 Environment Setup

Copy the example environment file and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env` with your GEE service account details:

```env
GEE_SERVICE_ACCOUNT=your-service-account@project.iam.gserviceaccount.com
GEE_KEY_FILE=path/to/your-service-account-key.json
GEE_PROJECT=your-gee-cloud-project-id
```

---

## 🚀 Running the Pipeline

### Full Pipeline (End-to-End)

```bash
python scripts/run_full_pipeline.py
```

### With Cached GEE Data (Skip Download)

```bash
python scripts/run_full_pipeline.py --skip-gee
```

### Custom Year Range

```bash
python scripts/run_full_pipeline.py --year1 2021 --year2 2026
```

### Running Tests

```bash
pytest validation/ -v
```

### Viewing the Dashboard

Open `dashboard/index.html` in any modern web browser. The interactive Folium conflict map (`dashboard/conflict_map.html`) is embedded within the dashboard via an iframe.

---

## 📂 Output Files

| File | Description |
|---|---|
| `data/raw/sentinel2_2021.tif` | Cloud-masked Sentinel-2 median composite for Jan 2021 |
| `data/raw/sentinel2_2026.tif` | Cloud-masked Sentinel-2 median composite for Jan 2026 |
| `data/processed/fractions_2021.npy` | Fractional abundance cube (3, rows, cols) for 2021 |
| `data/processed/fractions_2026.npy` | Fractional abundance cube (3, rows, cols) for 2026 |
| `data/processed/change_matrix.npy` | Fractional change matrix (2026 − 2021) |
| `data/processed/final_heatmap.png` | 4-panel heatmap visualization at 300 DPI |
| `data/processed/validation_report.png` | Confusion matrix for ground-truth validation |
| `data/conflict_events.geojson` | Elephant conflict GPS event dataset |
| `dashboard/conflict_map.html` | Interactive Folium map with all overlays |
| `dashboard/index.html` | Main scientific dashboard |

---

## ⚠️ Limitations & Future Work

1. **Endmember Selection:** Current pure-pixel endmembers are manually selected. Future work should implement automated endmember extraction (e.g., N-FINDR, PPI algorithms).
2. **Temporal Resolution:** Analysis uses January snapshots for 2021 and 2026. A monthly time-series analysis would capture seasonal vegetation dynamics.
3. **Spatial Scope:** Currently limited to the Bannerghatta ESZ. The pipeline is designed to be extensible to other ESZs across the Western Ghats.
4. **Conflict Data:** The conflict event dataset is seeded with realistic locations and dates from news reports. Integration with official Karnataka Forest Department records would enhance validation.
5. **Three-Endmember Limitation:** The LSMA model uses three endmembers (Concrete, Canopy, Soil). Adding Water and Shadow endmembers would reduce residual error in complex scenes.

---

## 📚 References

1. Settle, J.J. & Drake, N.A. (1993). *Linear mixing and the estimation of ground cover proportions.* International Journal of Remote Sensing, 14(6), 1159–1177.
2. ESA (2021). *Sentinel-2 User Handbook.* European Space Agency. https://sentinel.esa.int/web/sentinel/user-guides/sentinel-2-msi
3. Gorelick, N. et al. (2017). *Google Earth Engine: Planetary-scale geospatial analysis for everyone.* Remote Sensing of Environment, 202, 18–27.
4. Adams, J.B. et al. (1986). *Spectral mixture modeling: A new analysis of rock and soil types at the Viking Lander 1 site.* Journal of Geophysical Research, 91(B8), 8098–8112.
5. Karnataka Forest Department. *Human-Wildlife Conflict Reports, Bannerghatta Division.* (2021–2026).

---

## 📄 License

This project is developed for academic research purposes as part of a computational ecology study. All satellite imagery is sourced from the Copernicus Open Access Hub under the terms of the EU Copernicus programme.

---

*© 2026 Bannerghatta ESZ Research Team | Built with Sentinel-2, GEE & NNLS | Bengaluru, Karnataka*
