# Clustering Provinsi dan Prediksi Tren Penyakit Kronis Anak di Indonesia

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io/)

Proyek Tugas Akhir Mata Kuliah **Pembelajaran Mesin** (Jurusan Teknik Informatika, Fakultas Ilmu Komputer, Universitas Sriwijaya) untuk **Tema 2: Clustering Provinsi di Indonesia Berdasarkan Penyakit Kronis Anak**.

Repositori ini berisi notebook analisis lengkap (`Tema2_Clustering_dan_Prediksi_Penyakit_Kronis_Anak.ipynb`) serta dashboard analitik interaktif dan Sistem Pendukung Keputusan berbasis *rule* kuartil atas (Q3) dan Machine Learning (`app.py`).

---

## Ringkasan Masalah & Tujuan

Pemantauan prevalensi penyakit kronis anak (asma, pneumonia, dan anemia) antarprovinsi diperlukan agar intervensi kesehatan daerah lebih tepat sasaran. Proyek ini menyelesaikan tiga komponen utama pada dataset `chronic_disease_children_trend.csv`:

1. **Unsupervised Learning (`AgglomerativeClustering` Ward vs `KMeans`):** Mengelompokkan provinsi berdasarkan kesamaan profil prevalensi ketiga penyakit.
2. **Supervised Learning (`RandomForestRegressor` vs `DecisionTreeRegressor` vs *Naive* & *Mean Baseline*):** Memprediksi angka prevalensi tahun berikutnya ($t+1$) berdasarkan provinsi dan kondisi prevalensi tahun berjalan ($t$).
3. **Prototype SPK (Streamlit):** Menggabungkan hasil proyeksi model terbaik, pemetaan cluster wilayah, dan aturan ambang batas Q3 aktual dataset menjadi rekomendasi intervensi kesehatan.

---

## Dataset

File: `chronic_disease_children_trend.csv`

- **Ukuran data mentah:** 54 baris × 5 kolom (terdiri atas 30 baris data terisi dan 24 baris kosong total `NaN` yang dibersihkan saat preprocessing).
- **Cakupan wilayah dan tahun:**
  - Jawa Barat (2015–2023, 9 baris)
  - Jawa Tengah (2015–2023, 9 baris)
  - Jawa Timur (2015–2023, 9 baris)
  - Sumatera Selatan (2015–2017, 3 baris)
- **Variabel & Nilai Kuartil Atas (Q3 / Persentil 75%):**
  - `Province` — Nama provinsi
  - `Year` — Tahun pencatatan
  - `Asthma_Prevalence_pct` — Prevalensi asma pada anak (%, Q3 = `10.85%`)
  - `Pneumonia_Prevalence_pct` — Prevalensi pneumonia pada anak (%, Q3 = `4.48%`)
  - `Anemia_Prevalence_pct` — Prevalensi anemia pada anak (%, Q3 = `29.06%`)

---

## Metodologi & Hasil Evaluasi

### 1. Preprocessing
- Menghapus 24 baris kosong total (`NaN` di seluruh kolom) hingga tersisa 30 baris valid tanpa duplikat.
- Mempertahankan dua nilai tinggi pneumonia di Sumatera Selatan (2016: 8,62%; 2017: 8,15%) karena merupakan kondisi epidemiologis nyata wilayah tersebut.
- Menggunakan `StandardScaler` untuk normalisasi fitur clustering, serta `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) di dalam `Pipeline` regresi setelah split kronologis (`Year <= 2020` sebagai data latih [20 pasangan], `Year >= 2021` sebagai data uji [6 pasangan]). Fitur mentah `Year` tidak dimasukkan ke model pohon agar prediksi pada 2022–2024 tidak bergantung pada angka tahun di luar rentang latih.

### 2. Perbandingan Clustering (`k = 3`)

| Algoritma | Silhouette Score | Davies–Bouldin Index | Pemisahan Provinsi |
| :--- | :---: | :---: | :--- |
| **Hierarchical Clustering (Ward)** | **0.4987** | **0.6191** | 100% murni per provinsi |
| K-Means (`n_init=10`) | 0.4932 | 0.6909 | 1 tahun Jateng (2018) tercampur ke Sumsel |

| Cluster (Hierarchical) | Anggota Provinsi | Rata-rata Asma | Rata-rata Pneumonia | Rata-rata Anemia | Karakteristik Utama |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Cluster 0** | Jawa Barat, Jawa Tengah | 10,84% | 3,82% | 28,59% | Beban ganda asma dan anemia tinggi |
| **Cluster 1** | Sumatera Selatan | 7,61% | 7,60% | 24,93% | Risiko pneumonia tertinggi |
| **Cluster 2** | Jawa Timur | 7,09% | 3,31% | 23,57% | Prevalensi relatif rendah-sedang |

### 3. Perbandingan Regresi Tren Tahun Berikutnya (Test Set 2022–2023 & `TimeSeriesSplit`)

| Model | Test MAE (%) | Test RMSE (%) | Test MAPE (%) | Test R² | TSCV Mean MAE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline: Mean Train | 1.5981 | 1.7307 | 21.12% | -0.1167 | 1.7344 |
| Pembanding: Decision Tree (`max_depth=4`) | 1.1169 | 1.3061 | 13.28% | 0.4296 | 1.4041 |
| Baseline: Naive Persistence ($y_{t+1} = y_t$) | 1.0050 | 1.1827 | 14.17% | 0.3595 | 1.1885 |
| **Utama: Random Forest (`n=100`, `max_depth=4`)** | **0.7842** | **1.0248** | **12.00%** | **0.5625** | **1.0964** |

---

## Struktur Repositori

```text
.
├── Tema2_Clustering_dan_Prediksi_Penyakit_Kronis_Anak.ipynb  # Notebook utama (EDA, Preprocessing, Perbandingan Model, Evaluasi, SPK)
├── app.py                                                    # Dashboard analitik & SPK interaktif berbasis Streamlit
├── chronic_disease_children_trend.csv                        # Dataset prevalensi penyakit kronis anak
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
- **Program Studi:** Teknik Informatika (Reguler) — Fakultas Ilmu Komputer, Universitas Sriwijaya
