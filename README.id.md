**Language:** [English](README.md) | **Bahasa Indonesia**

# Analisis Klasifikasi Tingkat Keparahan Kebakaran Hutan dan Lahan (Karhutla) di Indonesia Berbasis dNBR dan Faktor Lingkungan

## Ringkasan Proyek

Penghitungan indeks keparahan kebakaran (*Differenced Normalized Burn Ratio* / **dNBR**) dari citra satelit Sentinel-2 membutuhkan citra bebas awan sebelum dan sesudah kebakaran. Di wilayah tropis seperti Indonesia yang memiliki tutupan awan tinggi sepanjang tahun, proses ini dapat memakan waktu berminggu-minggu hingga berbulan-bulan.

Proyek ini membangun pipeline machine learning untuk **mengestimasi tingkat keparahan (severity) karhutla pada skala kecamatan di Indonesia** hanya menggunakan fitur pra-kebakaran dan kontekstual lingkungan (topografi, meteorologi, dan vegetasi) yang tersedia jauh lebih cepat melalui **Google Earth Engine (GEE)** dan **NASA POWER API**, tanpa harus menunggu ketersediaan citra dNBR pasca-kebakaran.

---

## Struktur Repository

```text
.
├── 01_historical_data_cleaning.ipynb           # Pembersihan & explode data historis karhutla BNPB ke level kecamatan
├── 02_gee_dnbr_and_meteo_extraction.ipynb      # Ekstraksi fitur topografi, NDVI, dNBR (GEE) & meteorologi (NASA POWER)
├── 03_preprocessing_and_ensemble_modeling.ipynb # EDA, feature selection, SMOTE, hyperparameter tuning & stacking ensemble
├── .gitignore
├── README.md
└── README.id.md
```

---

## Sumber Data & Ekstraksi Fitur

Dataset dibangun dari integrasi beberapa sumber data spasial dan temporal (total **4.103 observasi** kejadian tingkat kecamatan pada rentang **2014–2026**):

1. **Data Kejadian Historis (BNPB Geoportal Data Bencana Indonesia)**  
   Data kejadian kategori *Kebakaran Hutan dan Lahan* distandardisasi dan di-*explode* ke tingkat unit analisis **kecamatan**.
2. **Batas Administrasi Kecamatan (GEE Asset)**  
   Shapefile batas kecamatan digunakan untuk agregasi poligon serta ekstraksi titik centroid (`lat`, `lon`).
3. **Topografi — USGS SRTM DEM 30m (via GEE)**  
   - `elevation`: Rata-rata ketinggian wilayah kecamatan (m)  
   - `slope`: Rata-rata kemiringan lereng wilayah kecamatan (°)
4. **Meteorologi — NASA POWER Daily API (Lookback 30 Hari)**  
   - Curah hujan: `rainfall`, `rainfall_3d`, `rainfall_7d`, `rainfall_30d`  
   - Kelembapan tanah: `soil_moisture`, `soil_moisture_7d`, `soil_moisture_14d`  
   - Cuaca & kekeringan: `temp_max`, `humidity`, `wind_speed`, `drought_index` (Z-score dari `rainfall_30d`)
5. **Vegetasi — MODIS MOD13A2 v6.1 (via GEE)**  
   - `ndvi`: *Normalized Difference Vegetation Index* pra-kebakaran (komposit 16 hari, resolusi 1 km).  
   *(Catatan: Fitur `tree_cover` dari MODIS MOD44B dieksklusi karena tingginya proporsi missing values pada level kecamatan akibat gangguan awan dan resolusi spasial).*
6. **Label Target — Sentinel-2 MSI SR Harmonized (via GEE)**  
   - Dihitung dari Band 8A (NIR) dan Band 12 (SWIR) dengan *cloud masking* Band SCL (`pre-fire` 90 hari, `post-fire` 30 hari).
   - Agregasi menggunakan **persentil ke-90** dari piksel terbakar (`dNBR > 0.1`) untuk menangkap sinyal keparahan lokal tanpa terdistorsi rata-rata area tidak terbakar.
   - Diklasifikasikan menjadi 4 kelas sesuai standar **UN-SPIDER / USGS**:

| Kelas Severity | Ambang Batas dNBR | Jumlah | Persentase |
| :--- | :---: | :---: | :---: |
| **Low** (`0`) | `0.100 ≤ dNBR < 0.270` | 414 | 10,09% |
| **Moderate-Low** (`1`) | `0.270 ≤ dNBR < 0.440` | 2.710 | 66,05% |
| **Moderate-High** (`2`) | `0.440 ≤ dNBR < 0.660` | 908 | 22,13% |
| **High** (`3`) | `dNBR ≥ 0.660` | 71 | 1,73% |
| **Total** | | **4.103** | **100%** |

---

## Metodologi Preprocessing & Pemodelan

1. **Pencegahan Label & Data Leakage**  
   - Seluruh kolom identitas (`Kecamatan_Clean`, `Tanggal Kejadian`, `Kabupaten`, `Provinsi`, `ID Kabupaten`) dan kolom turunan dNBR (`dnbr_mean`, `dnbr_max`, `dnbr_valid_area_ha`) dihapus sebelum pemodelan.
   - `StandardScaler` dan `SMOTE` hanya di-*fit* pada data latih setelah *train-test split*.
2. **Feature Selection (2 Tahap)**  
   - **Tahap 1 — Mutual Information (MI ≥ median 0,0528):** Menyaring 16 fitur kandidat menjadi 8 fitur.
   - **Tahap 2 — Korelasi Pearson (`|r| ≥ 0,90`):** Mengeliminasi `rainfall_30d` karena redundansi, menghasilkan **7 fitur final**:
     - `elevation` (MI: `0,1997`)
     - `lon` (MI: `0,1987`)
     - `lat` (MI: `0,1912`)
     - `slope` (MI: `0,1831`)
     - `ndvi` (MI: `0,1031`)
     - `drought_index` (MI: `0,0838`)
     - `soil_moisture_7d` (MI: `0,0581`)
3. **Train-Test Split & Penanganan Ketidakseimbangan Kelas**  
   - *Stratified split* **80:20** (`3.282` data latih, `821` data uji).
   - **Custom Partial SMOTE** pada data latih (setelah scaling) agar representasi kelas minoritas meningkat tanpa distorsi ekstrem:
     - `Moderate-Low`: 2.168 (100%, tidak diubah)
     - `Moderate-High`: 726 → 1.517 (70% dari mayoritas)
     - `Low`: 331 → 1.084 (50% dari mayoritas)
     - `High`: 57 → 758 (35% dari mayoritas)
4. **Pemodelan & Tuning**  
   Ketiga model dituning menggunakan `GridSearchCV` 5-fold dengan metrik optimasi `f1_macro`:
   - **Random Forest** (`n_estimators=500`, `max_depth=None`, `max_features='sqrt'`, `min_samples_split=5`, `min_samples_leaf=1`)
   - **XGBoost** (`n_estimators=500`, `max_depth=8`, `learning_rate=0.1`, `reg_lambda=5.0`)
   - **Stacking Ensemble** (Base learners: tuned Random Forest + XGBoost; Meta-learner: Logistic Regression dengan `C=10.0`, `passthrough=False`)

---

## Hasil Evaluasi (Test Set — 821 Sampel)

| Model | Accuracy | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: |
| Random Forest | 0,7320 | 0,5561 | 0,7270 |
| XGBoost | 0,7320 | 0,5796 | 0,7296 |
| **Stacking Ensemble** | **0,7442** | **0,5962** | **0,7403** |

**Temuan Utama:**
- **Stacking Ensemble** mencatat performa terbaik di seluruh metrik utama (Macro F1 `0,5962`, Accuracy `74,42%`), menggabungkan stabilitas Random Forest pada kelas mayoritas dan sensitivitas XGBoost pada kelas minoritas (`High` F1 = `0,5000`, recall = `0,5714`).
- Fitur **topografi dan spasial** (`elevation`, `lon`, `lat`, `slope`) mendominasi skor Mutual Information, diikuti oleh **vegetasi** (`ndvi`) serta **meteorologi** (`drought_index`, `soil_moisture_7d`).

---

## Cara Menjalankan Notebook

1. **Prasyarat:** Python 3.9+, akun Google Earth Engine (untuk notebook `02`), serta library `pandas`, `numpy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `earthengine-api`, `requests`, `matplotlib`, `seaborn`.
2. **Konfigurasi GEE (Notebook `02`):**  
   Set environment variable `GEE_PROJECT` ke ID project Google Cloud / Earth Engine Anda sebelum menjalankan notebook, serta unggah shapefile batas kecamatan ke GEE Assets di `projects/<GEE_PROJECT>/assets/kecamatan`.
3. **Urutan Eksekusi:**
   - `01_historical_data_cleaning.ipynb` — Membersihkan data mentah kejadian karhutla BNPB.
   - `02_gee_dnbr_and_meteo_extraction.ipynb` — Mengekstraksi fitur lingkungan GEE & NASA POWER serta label dNBR.
   - `03_preprocessing_and_ensemble_modeling.ipynb` — Melakukan EDA, feature selection, SMOTE, tuning, dan evaluasi model.
