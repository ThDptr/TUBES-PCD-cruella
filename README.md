# Deteksi Kondisi Daun Mangga (Classical Digital Image Processing)

Sistem deteksi tingkat keparahan kondisi visual daun mangga (**Sehat**, **Gejala Ringan**, dan **Sakit Berat**) berbasis **pengolahan citra digital klasik** (tanpa *deep learning* seperti CNN atau YOLO) menggunakan aplikasi web interaktif **Streamlit**.

**Mata Kuliah:** Pengolahan Citra Digital (IF25-40410) · Kelas RA  
**Dosen Pengampu:** Andika Setiawan, S.Kom., M.Cs.  
**Program Studi:** Teknik Informatika, Institut Teknologi Sumatera (ITERA) — 2026

## Anggota Kelompok 6 (Cruella)

| No | NIM | Nama | Peran |
| :--- | :--- | :--- | :--- |
| 1 | 123140043 | Tengku Hafid Diraputra | Project Lead |
| 2 | 123140010 | Margaretta Angela Manullang | Data Engineer & Annotator |
| 3 | 123140041 | Aprililianti | Computer Vision Engineer |
| 4 | 123140056 | Vebri Yanti | Evaluation & QA Analyst |
| 5 | 123140121 | Fanisa Aulia Safitri | Application Engineer |

## Kriteria Pelabelan Kondisi Daun

Klasifikasi dan pelabelan manual dataset primer mengacu pada tiga kategori berikut:

| Kelas | Kriteria Visual | Batas Area Cacat |
| :--- | :--- | :---: |
| **sehat** | Permukaan hijau segar merata, bentuk helai daun utuh, dan bebas bercak maupun jamur. | `< 2%` |
| **gejala_ringan** | Masih didominasi warna hijau, namun terdapat bintik putih/kuning/cokelat kecil, embun jelaga tipis, atau sobekan terbatas di sebagian kecil daun. | `± 2% – 20%` |
| **sakit_berat** | Pigmen hijau hilang sebagian besar hingga menyeluruh, tertutup lapisan embun jelaga hitam pekat, bercak nekrosis cokelat meluas, atau menguning/mengering parah. | `> 20%` |

## Alur Metode (*Classical Computer Vision*)

1. **Pra-pemrosesan Citra:** Menyeragamkan ukuran citra (`512 px`), menerapkan **CIELAB CLAHE** (`clipLimit=2.0`, grid `8×8`) + *Gaussian Blur* `5×5` untuk isolasi daun dari bayangan kertas HVS, serta *Gaussian Blur* `3×3` pada citra asli untuk ekstraksi gejala agar warna hijau tua sehat tidak tergelapkan.
2. **Segmentasi HSV & CIELAB:** Memisahkan objek daun dari latar kertas HVS putih, lalu mendeteksi gejala di dalam interior daun:
   - **Klorosis (Menguning):** Ambang *Hue* relatif terhadap median daun dan kanal `a*` CIELAB.
   - **Nekrosis Cokelat & Embun Jelaga (Hitam):** Ambang HSV adaptif terhadap persentil ke-75 daun dan *Excess Green Index* (`2G - R - B`).
   - **Bercak Putih (Jamur Tepung) & Bercak Lokal:** Deteksi saturasi rendah relatif dan *Morphological Top-Hat* pada kanal `a*` CIELAB.
3. **Morphological Filtering:** Operasi *Closing* dan *Opening* elips untuk merapikan masker daun dan menyambungkan bercak gejala.
4. **Region Labeling (`connectedComponentsWithStats`, 8-connectivity):** Memilih komponen daun terbesar, membuang *noise* kecil (`< 8 px`), dan memberi nomor label (`#1`, `#2`, dst.) pada tiap bercak.
5. **Klasifikasi Berbasis Aturan:** Membandingkan persentase luas area gejala terhadap luas interior daun dengan batas **`T1 = 2,0%`** (`sehat` → `gejala_ringan`) dan **`T2 = 20,0%`** (`gejala_ringan` → `sakit_berat`).

## Dataset Primer

Dataset primer terdiri atas **60 foto daun mangga dewasa** di atas latar kertas HVS putih beserta *ground truth* poligon dari Roboflow:
- `Dataset_Final/` — 60 citra asli (`daun_001.jpg` – `daun_060.jpg`)
- `Dataset_primer_labeled/` — Masker poligon Roboflow per kelas: `sehat` (21), `gejala_ringan` (20), dan `sakit_berat` (19)

## Ringkasan Hasil Evaluasi (60 Citra, `T1 = 2,0%`, `T2 = 20,0%`)

| Metrik Evaluasi | Nilai |
| :--- | :---: |
| **Mean IoU Segmentasi Daun** | **0,9247** |
| **Mean Dice Segmentasi Daun** | **0,9604** |
| **Akurasi Klasifikasi (60 Citra)** | **56,67%** |
| **Macro-F1 Score** | **0,5496** |
| **Kecepatan Rata-rata** | **43,5 ms / citra** |

## Struktur Proyek

```text
TUBES-PCD-cruella-main/
├── app.py                     # Antarmuka aplikasi web Streamlit
├── pipeline.py                # Modul inti pemrosesan citra, evaluasi, & klasifikasi
├── requirements.txt           # Daftar pustaka Python yang diperlukan
├── Dataset_Final/             # 60 foto daun mangga primer
└── Dataset_primer_labeled/    # Masker ground truth Roboflow (sehat, gejala_ringan, sakit_berat)
```

## Cara Menjalankan Aplikasi Secara Lokal

1. Pastikan Python 3.9+ sudah terpasang, lalu instal pustaka yang dibutuhkan:

   ```bash
   pip install -r requirements.txt
   ```

2. Jalankan aplikasi Streamlit dari folder proyek:

   ```bash
   streamlit run app.py
   ```

3. Gunakan tab **🔍 Cek Foto Daun** untuk menguji foto satuan (unggah berkas atau kamera), tab **📊 Uji Akurasi & Kalibrasi** untuk menguji 60 citra dataset primer beserta inspeksi visualnya, dan panel sidebar untuk mendemokan studi ablasi maupun mereset pengaturan ke nilai awal.

## Catatan & Batasan

- Sistem menilai **tingkat keparahan visual** daun berdasarkan persentase area cacat terhadap luas daun, bukan mendiagnosis nama patogen atau jenis penyakit spesifik.
- Hasil paling optimal diperoleh pada foto **satu helai daun mangga dewasa** di atas latar **kertas HVS putih polos** dengan pencahayaan merata.
