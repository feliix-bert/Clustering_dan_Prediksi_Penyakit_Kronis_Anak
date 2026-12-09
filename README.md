# Clustering Provinsi dan Prediksi Tren Penyakit Kronis Anak di Indonesia

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io/)

Proyek Tugas Akhir Mata Kuliah **Pembelajaran Mesin** (Jurusan Teknik Informatika, Fakultas Ilmu Komputer, Universitas Sriwijaya) untuk **Tema 2: Clustering Provinsi di Indonesia Berdasarkan Penyakit Kronis Anak**.

Repositori ini berisi notebook analisis lengkap (`Tema2_Clustering_dan_Prediksi_Penyakit_Kronis_Anak.ipynb`) serta dashboard analitik interaktif dan Sistem Pendukung Keputusan berbasis *rule* kuartil atas (Q3) dan Machine Learning (`app.py`).

---

## Ringkasan Masalah & Tujuan

Pemantauan prevalensi penyakit kronis anak (asma, pneumonia, dan anemia) antarprovinsi diperlukan agar intervensi kesehatan daerah lebih tepat sasaran. Proyek ini menyelesaikan tiga komponen utama pada dataset `chronic_disease_children_trend.csv`:

1. **Unsupervised Learning (`KMeans` vs `AgglomerativeClustering`):** Mengelompokkan provinsi berdasarkan kesamaan profil prevalensi ketiga penyakit.
2. **Supervised Learning (`DecisionTreeRegressor` vs `RandomForestRegressor`):** Memprediksi angka prevalensi tahun berikutnya ($t+1$) berdasarkan provinsi dan kondisi prevalensi tahun berjalan ($t$).
3. **Prototype SPK (Streamlit):** Menggabungkan hasil proyeksi model terbaik, pemetaan cluster wilayah, dan aturan ambang batas Q3 aktual dataset menjadi rekomendasi intervensi kesehatan.

---

## Dataset

File: `chronic_disease_children_trend.csv`

- **Ukuran data:** 54 baris × 5 kolom (lengkap, 0 *missing value*, 0 duplikat).
- **Cakupan wilayah dan tahun:** 6 provinsi × 9 tahun penuh (2015–2023):
  - Bali (2015–2023, 9 baris)
  - DKI Jakarta (2015–2023, 9 baris)
  - Jawa Barat (2015–2023, 9 baris)
  - Jawa Tengah (2015–2023, 9 baris)
  - Jawa Timur (2015–2023, 9 baris)
  - Sumatera Selatan (2015–2023, 9 baris)
- **Variabel & Nilai Kuartil Atas (Q3 / Persentil 75%):**
  - `Province` — Nama provinsi
  - `Year` — Tahun pencatatan
  - `Asthma_Prevalence_pct` — Prevalensi asma pada anak (%, Q3 = `10.33%`)
  - `Pneumonia_Prevalence_pct` — Prevalensi pneumonia pada anak (%, Q3 = `7.48%`)
  - `Anemia_Prevalence_pct` — Prevalensi anemia pada anak (%, Q3 = `29.53%`)

---

## Metodologi & Hasil Evaluasi

### 1. Preprocessing
- Verifikasi 54 baris data (0 *missing value*, 0 duplikat, 0 *outlier* IQR) dan konversi tipe numerik.
- Menggunakan `StandardScaler` untuk normalisasi fitur clustering, serta `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) di dalam `Pipeline` regresi setelah split kronologis (`Year <= 2020` sebagai data latih [36 pasangan], `Year >= 2021` sebagai data uji [12 pasangan]). Fitur mentah `Year` tidak dimasukkan ke model pohon agar prediksi pada 2022–2024 tidak bergantung pada angka tahun di luar rentang latih.

### 2. Perbandingan Clustering (`k = 4`)

| Algoritma | Silhouette Score | Davies–Bouldin Index |
| :--- | :---: | :---: |
| **K-Means (`n_init=10`)** | **0.4620** | **0.7436** |
| Hierarchical Clustering (Ward) | 0.4122 | 0.8315 |

| Cluster (K-Means, `k = 4`) | Dominasi Wilayah | Rata-rata Asma | Rata-rata Pneumonia | Rata-rata Anemia | Karakteristik Utama |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Cluster 0** | Jawa Timur, sebagian Sumsel | 7,26% | 3,99% | 23,82% | Prevalensi relatif rendah-sedang |
| **Cluster 1** | Bali, sebagian Sumsel | 6,82% | 6,68% | 30,21% | Beban anemia tinggi & pneumonia sedang |
| **Cluster 2** | Jawa Barat, Jawa Tengah, Bali (1 thn) | 10,81% | 3,97% | 28,81% | Beban ganda asma dan anemia tinggi |
| **Cluster 3** | DKI Jakarta, sebagian Sumsel | 7,63% | 9,32% | 21,43% | Risiko pneumonia tertinggi |

### 3. Perbandingan Regresi Tren Tahun Berikutnya (Test Set 2022–2023 & `TimeSeriesSplit`)

| Model | Test MAE (%) | Test RMSE (%) | Test MAPE (%) | Test R² | TSCV Mean MAE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (`max_depth=4`) | 1.5679 | 1.9940 | 16.40% | 0.2589 | 1.5189 |
| **Random Forest (`n=100`, `max_depth=4`)** | **1.2284** | **1.6459** | **13.95%** | **0.5420** | **1.2676** |

---

## Struktur Repositori

```text
.
├── Tema2_Clustering_dan_Prediksi_Penyakit_Kronis_Anak.ipynb  # Notebook utama (EDA, Preprocessing, Perbandingan Model, Evaluasi, SPK)
├── app.py                                                    # Dashboard analitik & SPK interaktif berbasis Streamlit
├── chronic_disease_children_trend.csv                        # Dataset prevalensi penyakit kronis anak (54 baris, 6 provinsi)
├── requirements.txt                                          # Daftar dependensi Python
├── .gitignore                                                # Daftar file/folder lokal yang dikecualikan dari Git
└── README.md                                                 # Dokumentasi proyek
```

---

## Cara Menjalankan Secara Lokal

### 1. Clone Repositori
```bash
git clone https://github.com/feliix-bert/Clustering_dan_Prediksi_Penyakit_Kronis_Anak.git
cd Clustering_dan_Prediksi_Penyakit_Kronis_Anak
```

### 2. Buat Virtual Environment & Pasang Dependensi

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Jalankan Notebook atau Dashboard Streamlit

- **Menjalankan Dashboard Streamlit:**
  ```bash
  streamlit run app.py
  ```
  *(Jika di Windows terjadi kendala koneksi WebSocket pada `localhost`, gunakan `127.0.0.1`:)*
  ```powershell
  streamlit run app.py --server.address 127.0.0.1 --server.port 8503 --server.enableCORS false --server.enableXsrfProtection false
  ```

- **Membuka Notebook Utama:**
  Buka `Tema2_Clustering_dan_Prediksi_Penyakit_Kronis_Anak.ipynb` melalui Jupyter Lab, VS Code, atau unggah langsung beserta `chronic_disease_children_trend.csv` ke Google Colab.

---

## Informasi Akademik

- **Mata Kuliah:** Pembelajaran Mesin
- **Dosen Pengampu:** Rizki Kurniati, M.T.
- **Program Studi / Kelas:** Teknik Informatika — Reguler (L2), Fakultas Ilmu Komputer, Universitas Sriwijaya

**Anggota Kelompok:**

| No. | Nama Lengkap | NIM | Kelas |
| :---: | :--- | :--- | :---: |
| 1 | Alif Salsabil Salam | 09021182530019 | L2 |
| 2 | Fadila Mumtazah | 09021182530030 | L2 |
| 3 | Felix Gilbert | 09021282530114 | L2 |
| 4 | Galih Artha Ditha | 09021282530037 | L2 |
| 5 | Rahmad Febriansyah | 09021182530027 | L2 |
| 6 | Rana Kayla Ashadi | 09021182530021 | L2 |
