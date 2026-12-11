# Deteksi Kondisi Daun Mangga (*Classical Digital Image Processing*)

Aplikasi web interaktif berbasis **Streamlit** untuk mendeteksi tingkat keparahan kondisi visual daun mangga (**Sehat**, **Gejala Ringan**, dan **Sakit Berat**) menggunakan pendekatan **pengolahan citra digital klasik** (*classical computer vision*, tanpa *deep learning* seperti CNN atau YOLO).

**Mata Kuliah:** Pengolahan Citra Digital (IF25-40410) · Kelas RA  
**Dosen Pengampu:** Andika Setiawan, S.Kom., M.Cs.  
**Program Studi:** Teknik Informatika, Institut Teknologi Sumatera (ITERA) — 2026

---

## Anggota Kelompok 6 (Cruella)

| No | NIM | Nama | Peran |
| :--- | :--- | :--- | :--- |
| 1 | `123140043` | Tengku Hafid Diraputra | Project Lead |
| 2 | `123140010` | Margaretta Angela Manullang | Data Engineer & Annotator |
| 3 | `123140041` | Aprililianti | Computer Vision Engineer |
| 4 | `123140056` | Vebri Yanti | Evaluation & QA Analyst |
| 5 | `123140121` | Fanisa Aulia Safitri | Application Engineer |

---

## Kriteria Pelabelan Kondisi Daun

Pelabelan manual pada *dataset* primer mengacu pada persentase luas area cacat atau gejala visual terhadap luas daun dengan tiga kategori berikut:

| Kelas | Kriteria Visual | Batas Area Cacat |
| :--- | :--- | :---: |
| **`sehat`** | Warna hijau segar merata, helai daun utuh, serta bebas bercak maupun jamur. | `< 2%` |
| **`gejala_ringan`** | Masih didominasi warna hijau, namun terdapat bintik putih, kuning, atau cokelat kecil, embun jelaga tipis, atau sobekan terbatas pada sebagian kecil daun. | `± 2% – 20%` |
| **`sakit_berat`** | Pigmen hijau hilang sebagian besar hingga menyeluruh, tertutup embun jelaga hitam pekat, bercak nekrosis cokelat meluas, atau menguning/mengering parah. | `> 20%` |

---

## Alur Metode (*Classical Computer Vision*)

Pipeline pemrosesan citra dijalankan secara bertahap tanpa model pembelajaran mendalam:

1. **Pra-pemrosesan Citra**
   - Menyeragamkan ukuran citra ke lebar `512 px`.
   - Menerapkan **CIELAB CLAHE** (`clipLimit=2.0`, grid `8×8`) beserta *Gaussian Blur* `5×5` untuk membantu memisahkan daun dari bayangan kertas HVS.
   - Menerapkan *Gaussian Blur* `3×3` pada citra asli untuk ekstraksi gejala agar warna hijau tua yang sehat tidak ikut tergelapkan.
2. **Segmentasi HSV & CIELAB**
   - Memisahkan objek daun dari latar belakang kertas HVS putih.
   - Mendeteksi gejala di dalam area daun:
     - **Klorosis (Menguning):** Ambang *Hue* relatif terhadap nilai median daun dan kanal `a*` pada ruang warna CIELAB.
     - **Nekrosis Cokelat & Embun Jelaga (Hitam):** Ambang HSV adaptif terhadap persentil ke-75 daun dan *Excess Green Index* (`2G - R - B`).
     - **Bercak Putih (Jamur Tepung) & Bercak Lokal:** Deteksi saturasi rendah relatif dan *Morphological Top-Hat* pada kanal `a*` CIELAB.
3. **Penyaringan Morfologi (*Morphological Filtering*)**
   - Menerapkan operasi *Closing* dan *Opening* berbentuk elips untuk merapikan masker daun dan menghubungkan area gejala yang berdekatan.
4. **Pelabelan Region (`connectedComponentsWithStats`, 8-connectivity)**
   - Memilih komponen terhubung terbesar sebagai objek daun utama.
   - Menghapus *noise* berukuran kecil (`< 8 px`) dan memberi nomor label (`#1`, `#2`, dst.) pada tiap wilayah bercak yang terdeteksi.
5. **Klasifikasi Berbasis Aturan (*Rule-Based Classification*)**
   - Menghitung rasio luas area gejala terhadap luas interior daun, lalu mengklasifikasikan menggunakan ambang batas:
     - **`T1 = 2,0%`**: batas `sehat` → `gejala_ringan`
     - **`T2 = 20,0%`**: batas `gejala_ringan` → `sakit_berat`

---

## Dataset Primer

*Dataset* primer terdiri atas **60 foto daun mangga dewasa** di atas latar kertas HVS putih beserta anotasi poligon *ground truth* dari Roboflow:

- `Dataset_Final/` — 60 citra asli (`daun_001.jpg` – `daun_060.jpg`).
- `Dataset_primer_labeled/` — Masker poligon Roboflow per kelas, terdiri atas `sehat` (21 citra), `gejala_ringan` (20 citra), dan `sakit_berat` (19 citra).

---

## Ringkasan Hasil Evaluasi

Evaluasi dilakukan pada **60 citra *dataset* primer** menggunakan ambang batas **`T1 = 2,0%`** dan **`T2 = 20,0%`**:

| Metrik Evaluasi | Nilai |
| :--- | :---: |
| **Mean IoU Segmentasi Daun** | **0,9247** |
| **Mean Dice Segmentasi Daun** | **0,9604** |
| **Akurasi Klasifikasi (60 Citra)** | **56,67%** |
| **Macro-F1 Score** | **0,5496** |
| **Kecepatan Rata-rata** | **43,5 ms / citra** |

---

## Struktur Proyek

```text
TUBES-PCD-cruella-main/
├── app.py                     # Antarmuka aplikasi web Streamlit
├── pipeline.py                # Modul pemrosesan citra, evaluasi metrik, & klasifikasi aturan
├── requirements.txt           # Daftar dependensi pustaka Python
├── Dataset_Final/             # 60 foto asli daun mangga primer
└── Dataset_primer_labeled/    # Masker ground truth Roboflow (sehat, gejala_ringan, sakit_berat)
