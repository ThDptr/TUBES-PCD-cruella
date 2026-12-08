# Deteksi Kondisi Daun Mangga (HSV + Morfologi + Region Labeling)

Aplikasi **Pengolahan Citra Digital (PCD)** untuk mendeteksi, mensegmentasi, dan mengklasifikasikan tingkat keparahan gejala penyakit pada citra daun mangga berlatar kertas HVS putih, dilengkapi antarmuka web interaktif berbasis **Streamlit** serta validasi kuantitatif terhadap anotasi poligon **Roboflow**.

> **Kelompok 6 (Cruella)**  
> Tugas Besar Pengolahan Citra Digital (`IF25-40410`) — Program Studi Teknik Informatika, Institut Teknologi Sumatera (ITERA)

---

## Ringkasan Proyek

Sistem ini mengevaluasi kondisi kesehatan daun mangga menggunakan pendekatan *classical computer vision* tanpa pelatihan model *deep learning*. Pipeline memisahkan objek daun dari latar kertas HVS putih, mengisolasi jaringan **klorosis** (menguning) dan **nekrosis** (cokelat/kemerahan dan hitam/gelap), menghitung luas serta jumlah region bercak melalui **Connected Component Analysis (CCA)**, lalu mengklasifikasikan kondisi daun ke dalam tiga kelas:

- **Sehat** (`rasio_kerusakan < 2.50%`)
- **Gejala Ringan** (`2.50% <= rasio_kerusakan < 9.00%`)
- **Sakit Berat** (`rasio_kerusakan >= 9.00%`)

---

## Fitur Utama

1. **Eksplorasi Tahap demi Tahap (`app.py`)**
   - **Ringkasan Eksekutif**: Menampilkan metrik status prediksi, perbandingan *Ground Truth* Roboflow, rasio kerusakan daun (%), jumlah region bercak, serta 4 visualisasi utama (citra input `512×512`, *mask* daun, *mask* gejala, dan *overlay* deteksi).
   - **Tab 1 — CIELAB CLAHE & HSV**: Visualisasi kanal `L` sebelum/sesudah CLAHE, rekonstruksi CIELAB → RGB, *Gaussian Blur*, peta spektrum *Hue*, dan dekomposisi kanal `H`, `S`, `V` beserta rata-rata HSV area daun.
   - **Tab 2 — Thresholding & Morfologi Daun**: Tahapan pembentukan *mask* daun (`mask_leaf_raw` → *Closing* → *Opening* → CCA + *Fill Holes*) beserta statistik piksel daun, sehat, dan gejala.
   - **Tab 3 — Klorosis, Nekrosis & CCA**: Pemisahan jaringan hijau sehat, klorosis, nekrosis cokelat/hitam, pelabelan region bercak bernomor (`#1, #2, ...`), kontur daun & gejala, serta tabel rincian luas, proporsi, *bounding box*, dan *centroid* tiap region.
   - **Tab 4 — Validasi Mask Roboflow (IoU & Dice)**: Perhitungan *Intersection over Union* (IoU) dan *Dice Coefficient* untuk segmentasi daun maupun gejala, rasio kerusakan sistem vs. poligon Roboflow, dan peta komparasi TP/FP/FN.
   - **Tab 5 — Evaluasi Batch 60 Citra**: Menjalankan pipeline pada seluruh `Dataset_Final` secara sekaligus menggunakan parameter sidebar aktif dan menampilkan rekap akurasi, rata-rata IoU, serta Dice.
2. **Kalibrasi Interaktif di Sidebar**
   - Slider batas ambang **Sehat → Gejala Ringan** (`0.10%–10.00%`, default `2.50%`).
   - Slider batas ambang **Gejala Ringan → Sakit Berat** (`5.00%–60.00%`, default `9.00%`).
   - Slider **Luas Minimum Region Bercak** (`5–150 px`, default `35 px`).
3. **Dua Mode Input Citra**
   - Memilih langsung dari **60 citra** pada `Dataset_Final` (dengan filter kelas *Ground Truth*).
   - Mengunggah citra baru berformat `.jpg`, `.jpeg`, `.png`, `.bmp`, atau `.webp`.

---

## Arsitektur Pipeline (`pipeline.py`)

Pipeline utama diimplementasikan dalam fungsi `analisis_daun_mangga()` melalui 6 tahap berurutan:

| Tahap | Proses | Metode & Parameter |
| :--- | :--- | :--- |
| **1. Pra-pemrosesan** | Standarisasi ukuran & normalisasi pencahayaan | Resize ke `512×512` (`INTER_AREA`), konversi BGR → CIELAB, CLAHE pada kanal `L` (`clipLimit=2.0`, `tileGridSize=(8, 8)`), lalu `GaussianBlur(5×5)` |
| **2. Ruang Warna HSV** | Dekomposisi warna | Konversi BGR → HSV (`H: 0–179`, `S: 0–255`, `V: 0–255`) untuk memisahkan warna dari intensitas cahaya |
| **3. Segmentasi Daun** | Pemisahan daun dari latar HVS putih | Threshold awal `(S >= 38) \| ((V < 65) & (S >= 15))`, *Morphological Closing* elips `7×7`, *Morphological Opening* elips `3×3`, seleksi komponen terbesar (`8-connectivity`), dan pengisian lubang kontur |
| **4. Segmentasi Gejala** | Ekstraksi bercak di dalam `mask_leaf_final` | Mengecualikan hijau sehat (`33 <= H <= 88`, `S >= 45`, `V >= 32`); mengekstrak **Klorosis** (`14 <= H <= 31`, `S >= 50`, `V >= 70`), **Nekrosis Cokelat/Merah** (`(H <= 20) \| (H >= 165)`, `S >= 45`, `25 <= V <= 165`), dan **Nekrosis Hitam/Gelap** (`V < 60` di luar hijau sehat); dibersihkan dengan *Opening* `3×3` |
| **5. Region Labeling (CCA)** | Pelabelan & penyaringan bercak | `connectedComponentsWithStats(..., connectivity=8)`, memfilter komponen dengan luas `< min_lesion_area` (default `35 px`), mencatat `luas_px`, `persen_daun`, `bbox`, dan `centroid` |
| **6. Metrik & Validasi** | Klasifikasi & evaluasi *Ground Truth* | Rasio kerusakan `(luas_gejala / luas_daun) × 100%`, klasifikasi 3 kelas, serta perhitungan **IoU** dan **Dice** terhadap masker poligon Roboflow (`ekstrak_mask_roboflow` & `hitung_iou_dice`) |

Selain itu, `pipeline.py` menyediakan fungsi `kalibrasi_otomatis_dataset()` untuk mencari pasangan ambang `(t_ringan, t_berat)` dengan nilai *Macro-F1* tertinggi menggunakan *grid search* (`t_ringan`: `0.5–8.25` step `0.25`, `t_berat`: `4.0–24.5` step `0.5`).

---

## Struktur Repositori

```text
TUBES-PCD-cruella/
├── .devcontainer/
│   └── devcontainer.json       # Konfigurasi Dev Container / Codespaces (Python 3.11 + port 8501)
├── Dataset_Final/              # 60 citra uji primer daun mangga (daun_001.jpg .. daun_060.jpg)
├── Dataset_primer_labeled/     # Masker ground truth anotasi poligon Roboflow (.png)
│   ├── sehat/                  # 21 citra masker kelas Sehat
│   ├── gejala_ringan/          # 20 citra masker kelas Gejala Ringan
│   └── sakit_berat/            # 19 citra masker kelas Sakit Berat
├── app.py                      # Aplikasi antarmuka web Streamlit (5 tab analisis & evaluasi)
├── pipeline.py                 # Implementasi pipeline PCD, ekstraksi mask GT, metrik IoU/Dice, & kalibrasi
├── requirements.txt            # Dependensi Python
└── .gitignore                  # Pengecualian virtual environment, cache, dan secrets
```

---

## Dataset & Ground Truth

- **`Dataset_Final/`**: Berisi **60 citra RGB** daun mangga (`daun_001.jpg` hingga `daun_060.jpg`) dengan latar belakang kertas HVS putih.
- **`Dataset_primer_labeled/`**: Berisi **60 citra masker poligon Roboflow** berpasangan berdasarkan nama berkas (`stem`), terdiri atas:
  - `sehat`: 21 citra
  - `gejala_ringan`: 20 citra
  - `sakit_berat`: 19 citra
- Pada `ekstrak_mask_roboflow()`, piksel daun dipisahkan dari latar gelap (`R > 40 | G > 40 | B > 40`), sedangkan area poligon gejala diekstrak dari anotasi berwarna kuning/oranye (`R > 125 & G > 115 & B < 115`) dan merah (`R > 125 & G < 115 & B < 115`).

---

## Evaluasi Kuantitatif (Parameter Default)

Pengujian pipeline pada seluruh **60 citra** (`Dataset_Final` vs. `Dataset_primer_labeled`) dengan parameter default (`t_ringan = 2.50%`, `t_berat = 9.00%`, `min_lesion_area = 35 px`) menghasilkan metrik berikut:

| Metrik Evaluasi (60 Citra) | Nilai |
| :--- | :---: |
| **Rata-rata IoU Segmentasi Daun** | `0.9247` |
| **Rata-rata Dice Segmentasi Daun** | `0.9604` |
| **Rata-rata IoU Segmentasi Gejala** | `0.1583` |
| **Rata-rata Dice Segmentasi Gejala** | `0.2158` |
| **Akurasi Klasifikasi Keseluruhan** | `38.33%` |

> Segmentasi objek daun dari latar kertas HVS sudah sangat akurat (`IoU 0.9247`, `Dice 0.9604`), sedangkan akurasi klasifikasi dan IoU gejala masih dipengaruhi oleh variasi pencahayaan dan rentang warna antarbercak serta dapat dieksplorasi ulang melalui slider parameter di aplikasi atau fungsi `kalibrasi_otomatis_dataset()`.

---

## Cara Menjalankan

### 1. Menjalankan Secara Lokal

Pastikan Python (disarankan Python 3.11+) sudah terpasang, lalu jalankan perintah berikut di direktori proyek:

```bash
# 1. Clone repositori
git clone https://github.com/ThDptr/TUBES-PCD-cruella.git
cd TUBES-PCD-cruella

# 2. Buat dan aktifkan virtual environment (opsional tapi disarankan)
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Instal dependensi
pip install -r requirements.txt

# 4. Jalankan aplikasi Streamlit
streamlit run app.py
```

Aplikasi akan tersedia secara lokal pada `http://localhost:8501`.

### 2. Menggunakan GitHub Codespaces / Dev Container

Repositori telah dilengkapi konfigurasi `.devcontainer/devcontainer.json` berbasis `mcr.microsoft.com/devcontainers/python:1-3.11-bookworm`. Saat dibuka di Codespaces atau VS Code Dev Containers, dependensi dari `requirements.txt` akan terinstal otomatis dan server Streamlit dijalankan pada port `8501`.

---

## Dependensi

Tercantum pada `requirements.txt`:

- `streamlit>=1.35.0`
- `opencv-python-headless>=4.9.0`
- `numpy>=1.26.0`
- `pandas>=2.0.0`
