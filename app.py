import cv2
import numpy as np
import pandas as pd
import streamlit as st
from pipeline import (
    BEST_T_BERAT,
    BEST_T_RINGAN,
    DEFAULT_MIN_AREA,
    analisis_daun_mangga,
    indeks_dataset_primer,
)

st.set_page_config(
    page_title="Deteksi Kondisi Daun Mangga - PCD Kelompok 6 (Cruella)",
    page_icon="🍃",
    layout="wide",
)


def bgr_to_rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def decode_uploaded_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


# =============================================================================
# HEADER APLIKASI
# =============================================================================
st.title("Deteksi Kondisi Daun Mangga (HSV + Morfologi + Region Labeling)")
st.caption(
    "Kelompok 6 (Cruella) • Tugas Besar Pengolahan Citra Digital (IF25-40410) • Teknik Informatika ITERA"
)

# =============================================================================
# SIDEBAR: PARAMETER KALIBRASI & SUMBER CITRA
# =============================================================================
st.sidebar.header("Parameter Kalibrasi")
t_ringan = st.sidebar.slider(
    "Batas Sehat → Gejala Ringan (%)",
    min_value=0.10,
    max_value=10.00,
    value=float(BEST_T_RINGAN),
    step=0.10,
)
t_berat = st.sidebar.slider(
    "Batas Gejala Ringan → Sakit Berat (%)",
    min_value=5.00,
    max_value=60.00,
    value=float(BEST_T_BERAT),
    step=0.50,
)
min_area = st.sidebar.slider(
    "Luas Minimum Region Bercak (piksel)",
    min_value=5,
    max_value=150,
    value=int(DEFAULT_MIN_AREA),
    step=5,
)

st.sidebar.divider()
st.sidebar.header("Sumber Citra Uji")
mode_input = st.sidebar.radio(
    "Pilih metode input citra:",
    options=["Pilih dari Dataset_Final (60 Citra)", "Unggah Citra Baru"],
    index=0,
)

img_bgr = None
gt_mask_bgr = None
kelas_gt = None
nama_citra_aktif = "-"

if mode_input == "Pilih dari Dataset_Final (60 Citra)":
    daftar_dataset = indeks_dataset_primer("Dataset_Final", "Dataset_primer_labeled")

    if not daftar_dataset:
        st.warning(
            "Folder `Dataset_Final` tidak ditemukan atau kosong. Pastikan folder berada sejajar dengan `app.py`."
        )
    else:
        filter_kelas = st.sidebar.selectbox(
            "Filter Kelas Ground Truth:",
            options=["Semua Kelas", "Sehat", "Gejala Ringan", "Sakit Berat"],
            index=0,
        )

        if filter_kelas != "Semua Kelas":
            daftar_terfilter = [
                item for item in daftar_dataset if item["label_gt"] == filter_kelas
            ]
        else:
            daftar_terfilter = daftar_dataset

        if not daftar_terfilter:
            st.sidebar.info("Tidak ada citra pada filter kelas tersebut.")
        else:
            opsi_label = [
                f"{item['nama']}  |  GT: {item['label_gt']}" for item in daftar_terfilter
            ]
            idx_terpilih = st.sidebar.selectbox(
                f"Pilih Citra ({len(daftar_terfilter)} tersedia):",
                options=range(len(daftar_terfilter)),
                format_func=lambda i: opsi_label[i],
            )
            item_aktif = daftar_terfilter[idx_terpilih]
            nama_citra_aktif = item_aktif["nama"]
            kelas_gt = item_aktif["kelas_gt"]

            img_bgr = cv2.imread(item_aktif["path_citra"])
            if item_aktif["path_gt"]:
                gt_mask_bgr = cv2.imread(item_aktif["path_gt"])

            st.sidebar.success(
                f"**File:** `{item_aktif['nama']}`\n\n"
                f"**Ground Truth:** {item_aktif['label_gt']}\n\n"
                f"**Mask Roboflow:** {'Tersedia' if gt_mask_bgr is not None else 'Tidak ada'}"
            )
else:
    uploaded_file = st.file_uploader(
        "Unggah foto daun mangga berlatar kertas HVS putih",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )
    if uploaded_file is not None:
        nama_citra_aktif = uploaded_file.name
        img_bgr = decode_uploaded_image(uploaded_file)

# =============================================================================
# EKSEKUSI PIPELINE & TAMPILAN UTAMA
# =============================================================================
if img_bgr is None:
    st.info("Pilih citra dari `Dataset_Final` di sidebar kiri atau unggah foto daun mangga untuk memulai analisis.")
    st.stop()

hasil = analisis_daun_mangga(
    img_bgr=img_bgr,
    t_ringan=t_ringan,
    t_berat=t_berat,
    min_lesion_area=min_area,
    gt_mask_bgr=gt_mask_bgr,
    kelas_gt=kelas_gt,
)

# --- Baris Ringkasan Metrik Utama ---
val_gt = hasil["validasi_gt"]
if val_gt is not None and val_gt["cocok_kelas"] is not None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status Prediksi Sistem", hasil["label"])
    c2.metric(
        "Ground Truth Roboflow",
        val_gt["label_gt"],
        delta="Sesuai (Match)" if val_gt["cocok_kelas"] else "Melenceng (Mismatch)",
        delta_color="normal" if val_gt["cocok_kelas"] else "inverse",
    )
    c3.metric("Rasio Kerusakan Daun", f"{hasil['rasio_kerusakan']:.2f}%")
    c4.metric("Jumlah Region Bercak", f"{hasil['jumlah_bercak']} region")
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Status Kondisi Daun", hasil["label"])
    c2.metric("Rasio Kerusakan Daun", f"{hasil['rasio_kerusakan']:.2f}%")
    c3.metric("Jumlah Region Bercak", f"{hasil['jumlah_bercak']} region")

# --- 4 Visualisasi Ringkas Utama ---
col1, col2, col3, col4 = st.columns(4)
col1.image(
    bgr_to_rgb(hasil["img_resized"]),
    caption=f"1. Citra Input 512×512 ({nama_citra_aktif})",
    use_container_width=True,
)
col2.image(
    hasil["mask_leaf"],
    caption="2. Mask Daun Final (HSV + Morf + CCA)",
    use_container_width=True,
)
col3.image(
    hasil["mask_gejala"],
    caption="3. Mask Gejala Final (Klorosis/Nekrosis)",
    use_container_width=True,
)
col4.image(
    bgr_to_rgb(hasil["overlay"]),
    caption="4. Overlay Deteksi Gejala",
    use_container_width=True,
)

st.divider()

# =============================================================================
# TABS DETAIL TAHAP PEMROSESAN & VALIDASI GROUND TRUTH
# =============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. CIELAB CLAHE & HSV",
        "2. Thresholding & Morfologi Daun",
        "3. Klorosis, Nekrosis & CCA",
        "4. Validasi Mask Roboflow (IoU & Dice)",
        "5. Evaluasi Batch 60 Citra",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: PRA-PEMROSESAN CIELAB & KONVERSI RUANG WARNA HSV
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("Tahap 1: Normalisasi Pencahayaan (CIELAB CLAHE) & Gaussian Blur")
    st.markdown(
        "Kanal **L (Lightness)** pada ruang warna **CIELAB** diekualisasi secara adaptif (`clipLimit=2.0`, grid `8×8`) "
        "untuk meratakan bayangan kertas HVS tanpa merusak informasi kromatisitas (kanal `a` dan `b`), "
        "lalu dihaluskan dengan **Gaussian Blur 5×5** untuk meredam *noise* frekuensi tinggi."
    )
    t1_c1, t1_c2, t1_c3, t1_c4 = st.columns(4)
    t1_c1.image(
        hasil["lab_l_before"],
        caption="Kanal L Sebelum CLAHE",
        use_container_width=True,
    )
    t1_c2.image(
        hasil["lab_l_after"],
        caption="Kanal L Sesudah CLAHE",
        use_container_width=True,
    )
    t1_c3.image(
        bgr_to_rgb(hasil["img_clahe"]),
        caption="Hasil Rekonstruksi CIELAB → RGB",
        use_container_width=True,
    )
    t1_c4.image(
        bgr_to_rgb(hasil["img_blur"]),
        caption="Hasil Gaussian Blur (5×5)",
        use_container_width=True,
    )

    st.subheader("Tahap 2: Konversi & Dekomposisi Ruang Warna HSV")
    mean_hsv = hasil["mean_hsv_daun"]
    st.markdown(
        f"Citra hasil *blur* dikonversi dari BGR ke **HSV** (`0–179` untuk Hue, `0–255` untuk Saturation & Value). "
        f"Rata-rata nilai piksel di dalam area daun ini: **H = {mean_hsv['H']}**, **S = {mean_hsv['S']}**, **V = {mean_hsv['V']}**."
    )
    h1, h2, h3, h4 = st.columns(4)
    h1.image(
        bgr_to_rgb(hasil["vis_hue_spektrum"]),
        caption="Kanal Hue (H) - Peta Spektrum Warna",
        use_container_width=True,
    )
    h2.image(
        hasil["channel_h"],
        caption="Kanal Hue (H) - Skala Keabuan (0–179)",
        use_container_width=True,
    )
    h3.image(
        hasil["channel_s"],
        caption="Kanal Saturation (S) - Kemurnian Warna",
        use_container_width=True,
    )
    h4.image(
        hasil["channel_v"],
        caption="Kanal Value (V) - Kecerahan Piksel",
        use_container_width=True,
    )

# -----------------------------------------------------------------------------
# TAB 2: THRESHOLDING AWAL & MORFOLOGI SEGMENTASI DAUN
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("Tahap 3: Pemisahan Objek Daun dari Latar Kertas HVS Putih")
    st.markdown(
        "- **Thresholding Awal (`mask_leaf_raw`)**: Memilih piksel dengan saturasi warna cukup (`S ≥ 38`) atau bercak gelap pada daun (`V < 65` dan `S ≥ 15`).\n"
        "- **Morphological Closing (`7×7` Elips)**: Menutup celah tulang daun, kilau cahaya, dan menyambungkan tangkai daun.\n"
        "- **Morphological Opening (`3×3` Elips)**: Menghilangkan bintik *noise* bayangan di latar kertas HVS.\n"
        "- **Region Labeling (`8-connectivity`)**: Memilih komponen terluas sebagai objek daun utama "
        f"(ditemukan **{hasil['total_komponen_daun_raw']}** komponen kandidat sebelum seleksi) serta mengisi lubang internal."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.image(
        hasil["mask_leaf_raw"],
        caption="1. Thresholding Awal (mask_leaf_raw)",
        use_container_width=True,
    )
    m2.image(
        hasil["mask_leaf_close"],
        caption="2. Setelah Morphological Closing (7×7)",
        use_container_width=True,
    )
    m3.image(
        hasil["mask_leaf_open"],
        caption="3. Setelah Morphological Opening (3×3)",
        use_container_width=True,
    )
    m4.image(
        hasil["mask_leaf"],
        caption="4. Mask Daun Final (CCA + Fill Holes)",
        use_container_width=True,
    )

    st.info(
        f"**Statistik Luas Daun:** Total piksel daun = **{hasil['luas_daun_px']:,} px** "
        f"({hasil['luas_daun_px'] / (512 * 512) * 100:.2f}% dari kanvas 512×512) • "
        f"Jaringan sehat = **{hasil['luas_sehat_px']:,} px** • "
        f"Jaringan gejala = **{hasil['luas_gejala_px']:,} px**."
    )

# -----------------------------------------------------------------------------
# TAB 3: SEGMENTASI GEJALA & REGION LABELING (CCA)
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("Tahap 4: Pemisahan Jaringan Sehat, Klorosis, dan Nekrosis")
    st.markdown(
        "Di dalam batas `mask_leaf_final`, sistem memisahkan jaringan daun hijau sehat (`H: 33–88, S ≥ 45, V ≥ 32`) "
        "agar jaringan hijau pekat tidak salah terdeteksi sebagai nekrosis gelap, lalu mengekstrak:\n"
        "- **Klorosis**: Jaringan daun menguning (`H: 14–31, S ≥ 50, V ≥ 70`).\n"
        "- **Nekrosis Cokelat/Merah**: Bercak kecokelatan (`H ≤ 20, S ≥ 45, V: 25–160`).\n"
        "- **Nekrosis Hitam/Gelap**: Jaringan mati gelap (`V < 60` dan di luar rentang hijau sehat)."
    )

    g1, g2, g3, g4 = st.columns(4)
    g1.image(
        hasil["mask_hijau_sehat"],
        caption="Jaringan Hijau Sehat (Dikecualikan)",
        use_container_width=True,
    )
    g2.image(
        hasil["mask_klorosis"],
        caption=f"Mask Klorosis ({hasil['rasio_klorosis']:.2f}%)",
        use_container_width=True,
    )
    g3.image(
        hasil["mask_nekrosis_cokelat"],
        caption="Mask Nekrosis Cokelat",
        use_container_width=True,
    )
    g4.image(
        hasil["mask_nekrosis_hitam"],
        caption="Mask Nekrosis Hitam/Gelap",
        use_container_width=True,
    )

    st.subheader("Tahap 5: Pembersihan Morfologi & Region Labeling (CCA) Bercak")
    r1, r2, r3, r4 = st.columns(4)
    r1.image(
        hasil["mask_gejala_raw"],
        caption="Gabungan Gejala Mentah",
        use_container_width=True,
    )
    r2.image(
        hasil["mask_gejala_open"],
        caption="Setelah Opening (3×3)",
        use_container_width=True,
    )
    r3.image(
        bgr_to_rgb(hasil["vis_cca_gejala"]),
        caption=f"Peta Region Labeling ({hasil['jumlah_bercak']} region ≥ {min_area} px)",
        use_container_width=True,
    )
    r4.image(
        bgr_to_rgb(hasil["vis_kontur"]),
        caption="Kontur Daun (Hijau) & Gejala (Merah)",
        use_container_width=True,
    )

    if hasil["detail_region"]:
        st.markdown(
            f"**Rincian Region Bercak Terdeteksi** (dari total {hasil['total_bercak_raw']} kandidat sebelum filter luas minimum `{min_area} px`):"
        )
        df_region = pd.DataFrame(hasil["detail_region"]).rename(
            columns={
                "id_region": "ID Region",
                "luas_px": "Luas (piksel)",
                "persen_daun": "Proporsi terhadap Daun (%)",
                "bbox": "Bounding Box (x, y, w, h)",
                "centroid": "Centroid (x, y)",
            }
        )
        st.dataframe(df_region, use_container_width=True, hide_index=True)
    else:
        st.success("Tidak ditemukan region bercak gejala yang melewati luas minimum.")

# -----------------------------------------------------------------------------
# TAB 4: VALIDASI KUANTITATIF VS MASKER ROBOFLOW (IoU & DICE)
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("Validasi Segmentasi terhadap Ground Truth Poligon Roboflow")
    if val_gt is None:
        st.info(
            "Validasi IoU & Dice terhadap Ground Truth Roboflow hanya tersedia jika citra dipilih dari "
            "`Dataset_Final` yang memiliki pasangan anotasi di `Dataset_primer_labeled`."
        )
    else:
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("IoU Segmentasi Daun", f"{val_gt['iou_daun']:.4f}")
        v2.metric("Dice Segmentasi Daun", f"{val_gt['dice_daun']:.4f}")
        v3.metric("IoU Segmentasi Gejala", f"{val_gt['iou_gejala']:.4f}")
        v4.metric("Dice Segmentasi Gejala", f"{val_gt['dice_gejala']:.4f}")

        st.markdown(
            f"- **Rasio Kerusakan Prediksi vs. Anotasi Roboflow**: "
            f"**{hasil['rasio_kerusakan']:.2f}%** (Sistem) vs. **{val_gt['rasio_gt']:.2f}%** (Poligon Roboflow).\n"
            "- **Legenda Peta Komparasi Daun**: **Hijau** = True Positive (cocok), **Biru** = False Positive (over-segmentasi), **Merah** = False Negative (under-segmentasi)."
        )

        g_c1, g_c2, g_c3, g_c4 = st.columns(4)
        g_c1.image(
            bgr_to_rgb(val_gt["vis_gt_resized"]),
            caption="1. Ground Truth Roboflow (512×512)",
            use_container_width=True,
        )
        g_c2.image(
            val_gt["mask_gt_leaf"],
            caption="2. Mask Daun GT (Biner)",
            use_container_width=True,
        )
        g_c3.image(
            bgr_to_rgb(val_gt["vis_diff_daun"]),
            caption="3. Peta Komparasi Daun (TP/FP/FN)",
            use_container_width=True,
        )
        g_c4.image(
            val_gt["mask_gt_gejala"],
            caption="4. Mask Gejala GT (Kuning/Merah)",
            use_container_width=True,
        )

# -----------------------------------------------------------------------------
# TAB 5: EVALUASI BATCH SELURUH DATASET_FINAL (60 CITRA)
# -----------------------------------------------------------------------------
with tab5:
    st.subheader("Evaluasi Rekapitulasi Seluruh Dataset Primer (`Dataset_Final`)")
    st.markdown(
        "Tekan tombol di bawah untuk menjalankan *pipeline* pada seluruh **60 citra** secara langsung "
        "menggunakan parameter kalibrasi di sidebar saat ini, lalu menghitung rata-rata **IoU**, **Dice**, "
        "dan **Akurasi Klasifikasi**."
    )

    if st.button("Jalankan Evaluasi Lengkap 60 Citra"):
        daftar_all = indeks_dataset_primer("Dataset_Final", "Dataset_primer_labeled")
        if not daftar_all:
            st.error("Folder `Dataset_Final` tidak ditemukan.")
        else:
            baris_hasil = []
            progress = st.progress(0)
            for idx, item in enumerate(daftar_all):
                im = cv2.imread(item["path_citra"])
                gt_im = cv2.imread(item["path_gt"]) if item["path_gt"] else None
                res = analisis_daun_mangga(
                    im,
                    t_ringan=t_ringan,
                    t_berat=t_berat,
                    min_lesion_area=min_area,
                    gt_mask_bgr=gt_im,
                    kelas_gt=item["kelas_gt"],
                )
                vgt = res["validasi_gt"]
                baris_hasil.append(
                    {
                        "Citra": item["nama"],
                        "Ground Truth": item["label_gt"],
                        "Prediksi": res["label"],
                        "Status": "Sesuai" if (vgt and vgt["cocok_kelas"]) else "Salah",
                        "Rasio Sistem (%)": round(res["rasio_kerusakan"], 2),
                        "Rasio GT (%)": vgt["rasio_gt"] if vgt else None,
                        "Jumlah Region": res["jumlah_bercak"],
                        "IoU Daun": vgt["iou_daun"] if vgt else None,
                        "Dice Daun": vgt["dice_daun"] if vgt else None,
                        "IoU Gejala": vgt["iou_gejala"] if vgt else None,
                        "Dice Gejala": vgt["dice_gejala"] if vgt else None,
                    }
                )
                progress.progress((idx + 1) / len(daftar_all))

            df_all = pd.DataFrame(baris_hasil)
            akurasi = (df_all["Status"] == "Sesuai").mean() * 100.0
            mean_iou_daun = df_all["IoU Daun"].dropna().mean()
            mean_dice_daun = df_all["Dice Daun"].dropna().mean()
            mean_iou_gejala = df_all["IoU Gejala"].dropna().mean()

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Akurasi Keseluruhan (60 Citra)", f"{akurasi:.2f}%")
            b2.metric("Rata-rata IoU Daun", f"{mean_iou_daun:.4f}")
            b3.metric("Rata-rata Dice Daun", f"{mean_dice_daun:.4f}")
            b4.metric("Rata-rata IoU Gejala", f"{mean_iou_gejala:.4f}")

            st.dataframe(df_all, use_container_width=True, hide_index=True)