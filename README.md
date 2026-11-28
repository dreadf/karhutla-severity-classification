**Language:** **English** | [Bahasa Indonesia](README.id.md)

# Indonesia Forest & Land Fire (Karhutla) Burn Severity Classification

Machine learning pipeline for classifying district-level (*kecamatan*) wildfire burn severity in Indonesia using pre-fire and contextual environmental features (topography, meteorology, and vegetation).

## Overview

Measuring burn severity with the Differenced Normalized Burn Ratio (**dNBR**) from Sentinel-2 imagery requires cloud-free pre- and post-fire scenes. Because tropical regions like Indonesia experience heavy cloud cover year-round, obtaining clean post-fire imagery often takes weeks or months.

This project predicts **dNBR-based burn severity classes** using environmental data that is available within days from **Google Earth Engine (GEE)** and the **NASA POWER API**, without waiting for post-fire satellite composites.

---

## Repository Structure

```text
.
├── 01_historical_data_cleaning.ipynb           # Clean and explode BNPB historical fire records to kecamatan level
├── 02_gee_dnbr_and_meteo_extraction.ipynb      # Extract topography, NDVI, dNBR labels (GEE) & weather (NASA POWER)
├── 03_preprocessing_and_ensemble_modeling.ipynb # EDA, feature selection, SMOTE, tuning & stacking ensemble
├── .gitignore
├── README.md
└── README.id.md
```

---

## Data & Feature Engineering

The dataset combines **4,103 district-level fire incidents** across Indonesia (**2014–2026**):

1. **Historical Fire Incidents (BNPB Geoportal Data Bencana Indonesia)**  
   Filtered for *Kebakaran Hutan dan Lahan* (forest and land fires), standardized, and exploded to individual **kecamatan** observations.
2. **District Boundaries (GEE Asset)**  
   Kecamatan shapefile polygons used for spatial aggregation and centroid extraction (`lat`, `lon`).
3. **Topography — USGS SRTM DEM 30m (GEE)**  
   - `elevation`: Mean district elevation (m)  
   - `slope`: Mean terrain slope (°)
4. **Meteorology — NASA POWER Daily API (30-day lookback)**  
   - Rainfall: `rainfall`, `rainfall_3d`, `rainfall_7d`, `rainfall_30d`  
   - Soil moisture: `soil_moisture`, `soil_moisture_7d`, `soil_moisture_14d`  
   - Weather & drought: `temp_max`, `humidity`, `wind_speed`, `drought_index` (Z-score of `rainfall_30d`)
5. **Vegetation — MODIS MOD13A2 v6.1 (GEE)**  
   - `ndvi`: Pre-fire 16-day composite NDVI (1 km resolution).  
   *(Note: MODIS MOD44B `tree_cover` was dropped during extraction due to high missingness at the kecamatan level caused by cloud cover and resolution mismatch).*
6. **Target Labels — Sentinel-2 MSI SR Harmonized (GEE)**  
   - Computed from Band 8A (NIR) and Band 12 (SWIR) with SCL cloud masking (`90-day` pre-fire, `30-day` post-fire windows).
   - Aggregated using the **90th percentile** of burned pixels (`dNBR > 0.1`) so localized severe burns aren't washed out by unburned pixels across large districts.
   - Mapped to 4 **UN-SPIDER / USGS** severity classes:

| Severity Class | dNBR Threshold | Count | Share |
| :--- | :---: | :---: | :---: |
| **Low** (`0`) | `0.100 ≤ dNBR < 0.270` | 414 | 10.09% |
| **Moderate-Low** (`1`) | `0.270 ≤ dNBR < 0.440` | 2,710 | 66.05% |
| **Moderate-High** (`2`) | `0.440 ≤ dNBR < 0.660` | 908 | 22.13% |
| **High** (`3`) | `dNBR ≥ 0.660` | 71 | 1.73% |
| **Total** | | **4,103** | **100%** |

---

## Preprocessing & Modeling

1. **Leakage Prevention**  
   - Dropped all identifier columns (`Kecamatan_Clean`, `Tanggal Kejadian`, `Kabupaten`, `Provinsi`, `ID Kabupaten`) and dNBR-derived columns (`dnbr_mean`, `dnbr_max`, `dnbr_valid_area_ha`) before modeling.
   - Fit `StandardScaler` and `SMOTE` strictly on the training split.
2. **Two-Stage Feature Selection**  
   - **Stage 1 — Mutual Information (MI ≥ median 0.0528):** Narrowed 16 candidate features down to 8.
   - **Stage 2 — Pearson Correlation (`|r| ≥ 0.90`):** Removed `rainfall_30d` due to redundancy, leaving **7 final features**:
     - `elevation` (MI: `0.1997`)
     - `lon` (MI: `0.1987`)
     - `lat` (MI: `0.1912`)
     - `slope` (MI: `0.1831`)
     - `ndvi` (MI: `0.1031`)
     - `drought_index` (MI: `0.0838`)
     - `soil_moisture_7d` (MI: `0.0581`)
3. **Train-Test Split & Class Imbalance**  
   - **80:20 stratified split** (`3,282` train / `821` test).
   - **Custom Partial SMOTE** on the scaled training set to boost minority classes without over-generating synthetic samples:
     - `Moderate-Low`: 2,168 (100%, unchanged)
     - `Moderate-High`: 726 → 1,517 (70% of majority)
     - `Low`: 331 → 1,084 (50% of majority)
     - `High`: 57 → 758 (35% of majority)
4. **Models & Tuning**  
   All models were tuned using 5-fold `GridSearchCV` optimizing `f1_macro`:
   - **Random Forest** (`n_estimators=500`, `max_depth=None`, `max_features='sqrt'`, `min_samples_split=5`, `min_samples_leaf=1`)
   - **XGBoost** (`n_estimators=500`, `max_depth=8`, `learning_rate=0.1`, `reg_lambda=5.0`)
   - **Stacking Ensemble** (Base learners: tuned Random Forest + XGBoost; Meta-learner: Logistic Regression with `C=10.0`, `passthrough=False`)

---

## Results (Test Set — 821 Samples)

| Model | Accuracy | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: |
| Random Forest | 0.7320 | 0.5561 | 0.7270 |
| XGBoost | 0.7320 | 0.5796 | 0.7296 |
| **Stacking Ensemble** | **0.7442** | **0.5962** | **0.7403** |

**Key Takeaways:**
- **Stacking Ensemble** outperformed both standalone models across all metrics, combining Random Forest's stability on majority classes with XGBoost's stronger recall on minority classes (`High` F1 = `0.5000`, recall = `0.5714`).
- **Topography and location** (`elevation`, `lon`, `lat`, `slope`) carried the highest Mutual Information scores, followed by **vegetation** (`ndvi`) and **meteorology** (`drought_index`, `soil_moisture_7d`).

---

## Usage

1. **Requirements:** Python 3.9+, a Google Earth Engine account (for notebook `02`), and `pandas`, `numpy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `earthengine-api`, `requests`, `matplotlib`, `seaborn`.
2. **GEE Setup (Notebook `02`):**  
   Set the `GEE_PROJECT` environment variable to your Google Cloud / Earth Engine project ID, and upload the district boundary shapefile to GEE Assets at `projects/<GEE_PROJECT>/assets/kecamatan`.
3. **Run Order:**
   - `01_historical_data_cleaning.ipynb` — Clean raw BNPB incident records.
   - `02_gee_dnbr_and_meteo_extraction.ipynb` — Extract GEE & NASA POWER features and dNBR labels.
   - `03_preprocessing_and_ensemble_modeling.ipynb` — Run EDA, feature selection, SMOTE, tuning, and evaluation.
