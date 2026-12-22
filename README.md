# 🌊 Flood Risk Assessment & Early Warning System — Germany

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](https://opensource.org/license/mit)

A method demo of a flood risk pipeline for the Rhine valley: Random Forest, XGBoost, LSTM and U-Net on one workflow.

> **Status (December 2026): method demo with simulated data.** Only the list of river gauges is read live from the Pegelonline API. The river levels, the terrain (elevation, slope, TWI), the hourly data for the LSTM and the SAR patches for the U-Net are generated in the code (`np.random`). All scores below therefore describe the simulated data, not real floods. The daily automation, alerts and live map described in earlier versions of this README were never part of this repository. A rebuild with real Sentinel-1, Copernicus DEM, DWD and Pegelonline data is planned.

---

## 📍 Study Area

| Parameter | Value |
|---|---|
| Region | Rhine Valley, Germany (Mannheim → Köln) |
| Bounding box | 7.5–8.5°E, 49.5–50.5°N |
| Area | ~12,000 km² |
| Rivers covered | Rhine, Elbe, Danube (national monitoring) |
| Reference cities | Köln, Mainz, Koblenz, Dresden, Passau, Hamburg |
| CRS | EPSG:25832 (UTM Zone 32N — DE standard) |

---

## 🗂 Data sources (planned)

| Dataset | Provider | Used in this repository |
|---|---|---|
| Pegelonline WSV | Wasserstraßen- und Schifffahrtsverwaltung | station list (live API) |
| Sentinel-1 GRD, Copernicus DEM, DWD, VG250, OSM | Copernicus, DWD, BKG, OSM | not yet: replaced by simulated data |

---

## 🧱 Project structure

```
flood_risk_germany.py     ← the whole pipeline (simulated data, see Status)
01_flood_eda.png, 02_ml_results.png, 03_lstm_results.png, 04_unet_results.png, 09a_risk_maps.png
09d_flood_risk_map.html   ← Folium map of the simulated risk surface
```

---

## 🤖 Models and results (on simulated data)

### Machine Learning — Flood Susceptibility Classification

Input features: elevation (m), slope (°), TWI, distance to river (km), flow accumulation

| Model | Accuracy | Notes |
|---|---|---|
| Random Forest | ~0.98 | Feature importance: TWI > dist_river > elevation |
| XGBoost | ~0.98 | Best generalization |
| Gradient Boosting | ~0.97 | Slower but robust |
| SVM (RBF) | ~0.95 | Subsample 10k for speed |

### Deep Learning — LSTM River Level Forecasting

Architecture: 3-layer LSTM (128→64→32) + Huber loss · 48h input → 24h forecast

| Metric | Value |
|---|---|
| RMSE | ~0.08–0.15 m |
| MAE | ~0.05–0.10 m |
| R² | ~0.85–0.95 |

### Deep Learning — U-Net SAR Flood Segmentation

Architecture: 4-level encoder-decoder · BCE+Dice loss · 64×64px · 3 channels (VV, VH, NDWI)

| Metric | Value |
|---|---|
| Pixel Accuracy | ~0.96 |
| Dice Coefficient | ~0.87 |
| IoU (Jaccard) | ~0.80 |
| F1-Score | ~0.87 |
| Precision | ~0.89 |
| Recall | ~0.86 |

> ⚠ **Note:** U-Net metrics are from synthetic SAR patches (elliptical flood shapes, Gaussian backscatter). On real Sentinel-1 data, expect F1 ~0.75–0.85. Next step: fine-tune on [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) dataset.

---

## 🚀 Getting Started

### 1. Clone & setup

```bash
git clone https://github.com/ayouboihi/Flood_Risk_Assessment.git
cd Flood_Risk_Assessment
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib geopandas requests folium shapely \
            xgboost tensorflow scikit-learn seaborn
```

### 3. Run the pipeline

```bash
python flood_risk_germany.py
```

---

## 🛠 Tech Stack

| Category | Libraries |
|---|---|
| Geospatial | GeoPandas, Rasterio, GDAL, OSMnx, Folium, Shapely |
| Machine Learning | scikit-learn, XGBoost |
| Deep Learning | TensorFlow/Keras (LSTM, U-Net) |
| Data | NumPy, Pandas, Requests |
| Visualization | Matplotlib, Seaborn, Plotly, Folium |
| Remote Sensing | Sentinel-1 SAR, Copernicus DEM |

---

## 🔬 Methodology

### Risk Score Computation

```
Flood Risk Score = 0.40 × SAR flood probability (Sentinel-1)
                 + 0.35 × Topographic Wetness Index (normalized)
                 + 0.25 × Precipitation anomaly (DWD)
```

**TWI** = ln(flow_accumulation / tan(slope)) — quantifies terrain susceptibility to waterlogging

**Classes:** Very Low (0–0.2) · Low (0.2–0.4) · Medium (0.4–0.6) · High (0.6–0.8) · Very High (0.8–1.0)

### LSTM Feature Engineering

30-day / 48h lookback window with: river level lags (1h, 6h, 24h), rolling means, precipitation sums (6h, 24h), hourly + seasonal cyclical features

### U-Net Architecture

```
Input (64×64×3)
    ↓  Encoder: Conv→BN→Conv→BN×3 + MaxPool
    ↓  Bottleneck: 256 filters + Dropout(0.3)
    ↓  Decoder: ConvTranspose + Skip connections×3
    ↓  Output (64×64×1) sigmoid
Loss: BCE + Dice (handles class imbalance)
```

---

## 📋 Limitations & Next Steps

- [ ] Replace all simulated inputs with real data (Sentinel-1, Copernicus DEM, DWD, Pegelonline time series)
- [ ] Replace synthetic SAR data with real [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) dataset
- [ ] Add Copernicus DEM download automation via `cdsetool`
- [ ] Integrate BKG VG250 Gemeindegrenzen for true zonal statistics
- [ ] Add DWD radar precipitation (RADOLAN) as LSTM feature
- [ ] Deploy Streamlit dashboard for interactive exploration
- [ ] Fine-tune U-Net on Sen1Floods11 (target F1 > 0.80 on real data)
- [ ] Add SHAP explainability for Random Forest / XGBoost

---

## 📚 References

- Copernicus Emergency Management Service: https://emergency.copernicus.eu
- Pegelonline WSV API: https://www.pegelonline.wsv.de
- DWD Open Data: https://opendata.dwd.de
- Sen1Floods11 dataset: Bonafilia et al. (2020), CVPR Workshop
- U-Net: Ronneberger et al. (2015), MICCAI
- BKG VG250: https://www.bkg.bund.de

---

## 👤 Author

**Ayoub Oihi** — Geomatics Engineer · [ayouboihi.com](https://ayouboihi.com)  
🔗 [github.com/ayouboihi](https://github.com/ayouboihi)

---

## 📄 License

MIT License — see [LICENSE](https://opensource.org/license/mit)

Data licenses: Copernicus (open), DWD (open data DE), Pegelonline WSV (open data DE), BKG VG250 (open data DE), OpenStreetMap (ODbL)
