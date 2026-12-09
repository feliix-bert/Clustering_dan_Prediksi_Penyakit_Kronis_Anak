# Clustering Provinsi dan Prediksi Tren Penyakit Kronis Anak di Indonesia

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io/)

Proyek Tugas Akhir Mata Kuliah **Pembelajaran Mesin** (Jurusan Teknik Informatika, Fakultas Ilmu Komputer, Universitas Sriwijaya) untuk **Tema 2: Clustering Provinsi di Indonesia Berdasarkan Penyakit Kronis Anak**.

Repositori ini berisi notebook analisis lengkap (`Tema2_Clustering_dan_Prediksi_Penyakit_Kronis_Anak.ipynb`) serta dashboard analitik interaktif dan Sistem Pendukung Keputusan sederhana berbasis *rule* dan Machine Learning (`app.py`).

---

## Ringkasan Masalah & Tujuan

Pemantauan prevalensi penyakit kronis anak (asma, pneumonia, dan anemia) antarprovinsi diperlukan agar intervensi kesehatan daerah lebih tepat sasaran. Proyek ini menyelesaikan dua tugas utama pada dataset `chronic_disease_children_trend.csv`:

1. **Unsupervised Learning (`AgglomerativeClustering` — Ward Linkage, `k = 3`):** Mengelompokkan provinsi berdasarkan kesamaan profil prevalensi ketiga penyakit.
2. **Supervised Learning (`RandomForestRegressor`):** Memprediksi angka prevalensi asma, pneumonia, dan anemia untuk tahun berikutnya ($t+1$) berdasarkan data tahun berjalan ($t$) dan identitas provinsi.
3. **Prototype SPK (Streamlit):** Menggabungkan hasil prediksi regresi, pemetaan cluster wilayah, dan aturan ambang batas risiko (*rule-based*) menjadi rekomendasi intervensi kesehatan.

---

## Dataset

File: `chronic_disease_children_trend.csv`

- **Ukuran data mentah:** 54 baris × 5 kolom (terdiri atas 30 baris data terisi dan 24 baris kosong total `NaN` yang dibersihkan saat preprocessing).
- **Cakupan wilayah dan tahun:**
  - Jawa Barat (2015–2023, 9 baris)
  - Jawa Tengah (2015–2023, 9 baris)
  - Jawa Timur (2015–2023, 9 baris)
  - Sumatera Selatan (2015–2017, 3 baris)
- **Variabel:**
  - `Province` — Nama provinsi
  - `Year` — Tahun pencatatan
  - `Asthma_Prevalence_pct` — Prevalensi asma pada anak (%)
  - `Pneumonia_Prevalence_pct` — Prevalensi pneumonia pada anak (%)
  - `Anemia_Prevalence_pct` — Prevalensi anemia pada anak (%)

---

## Metodologi & Hasil Evaluasi

### 1. Preprocessing
- Menghapus 24 baris kosong total (`NaN` di seluruh kolom) hingga tersisa 30 baris valid tanpa duplikat.
- Mempertahankan dua nilai tinggi pneumonia di Sumatera Selatan (2016: 8,62%; 2017: 8,15%) karena merupakan kondisi epidemiologis nyata wilayah tersebut.
- Menggunakan `StandardScaler` untuk normalisasi fitur numerik pada clustering dan `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) di dalam `Pipeline` pada data regresi setelah split kronologis (`Year <= 2020` sebagai data latih [20 pasangan], `Year >= 2021` sebagai data uji [6 pasangan]).

### 2. Hasil Clustering (`AgglomerativeClustering`, Ward, `k = 3`)
- **Silhouette Score:** `0.4987`
- **Davies–Bouldin Index:** `0.6191`

| Cluster | Anggota Provinsi | Rata-rata Asma | Rata-rata Pneumonia | Rata-rata Anemia | Karakteristik Utama |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Cluster 0** | Jawa Barat, Jawa Tengah | 10,84% | 3,82% | 28,59% | Beban ganda asma dan anemia tinggi |
| **Cluster 1** | Sumatera Selatan | 7,61% | 7,60% | 24,93% | Risiko pneumonia tertinggi |
| **Cluster 2** | Jawa Timur | 7,09% | 3,31% | 23,57% | Prevalensi relatif rendah-sedang |

### 3. Hasil Regresi Tren Tahun Berikutnya (`RandomForestRegressor`, `n_estimators=100`, `max_depth=4`)
Evaluasi pada **Test Set Kronologis (target tahun 2022–2023)**:
- **MAE:** `0.7462%`
- **RMSE:** `0.9193%`
- **MAPE:** `11.8306%`
- **R²:** `0.6100`

---

## Struktur Repositori

```text
.
├── Tema2_Clustering_dan_Prediksi_Penyakit_Kronis_Anak.ipynb  # Notebook utama (EDA, Preprocessing, Modelling, Evaluasi, SPK)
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
