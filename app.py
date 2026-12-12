"""Aplikasi demo Streamlit - Deteksi Kondisi Daun Mangga (Kelompok Cruella, PCD ITERA)."""
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from pipeline import (
    KELAS_URUTAN,
    LABEL_TAMPIL,
    T_BERAT_DEFAULT,
    T_RINGAN_DEFAULT,
    Opsi,
    analisis_daun,
    baca_gt_mask,
    iou_dice,
    klasifikasi,
    muat_dataset,
)

st.set_page_config(page_title="Deteksi Kondisi Daun Mangga - Cruella", page_icon="🥭", layout="wide")

WARNA = {"sehat": "#2e9e5b", "gejala_ringan": "#d9a406", "sakit_berat": "#d64545", "tidak_terdeteksi": "#6b7280"}


def badge(kelas, label):
    st.markdown(
        f"<div style='background:{WARNA.get(kelas,'#6b7280')};color:white;padding:14px 18px;border-radius:12px;"
        f"font-size:1.5rem;font-weight:700;text-align:center'>{label}</div>",
        unsafe_allow_html=True,
    )


def decode(file_bytes):
    return cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)


# ------------------------------------------------------------------ sidebar
DEFAULTS_SB = {
    "sb_ruang": "HSV (Metode Utama)",
    "sb_mode": "Otomatis (Menyesuaikan Warna Daun)",
    "sb_clahe": True,
    "sb_morf": True,
    "sb_reg": True,
    "sb_min_area": 8,
    "sb_putih": True,
    "sb_t1": float(T_RINGAN_DEFAULT),
    "sb_t2": float(T_BERAT_DEFAULT),
}
for _k, _v in DEFAULTS_SB.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


def _reset_sidebar():
    for _k, _v in DEFAULTS_SB.items():
        st.session_state[_k] = _v


with st.sidebar:
    st.header("⚙️ Pengaturan")
    st.caption("Pengaturan awal sudah optimal. Anda bisa mengubah opsi di bawah untuk menguji pengaruh tiap langkah.")
    st.button("🔄 Reset ke Pengaturan Awal", on_click=_reset_sidebar, use_container_width=True)
    ruang = st.radio("Metode Warna", ["HSV (Metode Utama)", "RGB (Pembanding)"], key="sb_ruang")
    mode = st.radio(
        "Cara Deteksi Bercak",
        ["Otomatis (Menyesuaikan Warna Daun)", "Aturan Tetap (Versi Awal)"],
        key="sb_mode",
        disabled=ruang.startswith("RGB"),
    )
    st.subheader("Langkah Pemrosesan")
    use_clahe = st.toggle("Perataan Cahaya (CLAHE)", key="sb_clahe")
    use_morf = st.toggle("Penghalusan Bentuk (Morfologi)", key="sb_morf")
    use_reg = st.toggle("Seleksi Objek & Buang Tulang Daun (Region Labeling)", key="sb_reg")
    min_area = st.slider("Ukuran Bercak Terkecil (piksel)", 4, 150, step=2, key="sb_min_area", disabled=not use_reg)
    putih = st.toggle("Ikut Hitung Bercak Putih / Jamur Tepung", key="sb_putih", disabled=ruang.startswith("RGB"))

    is_adaptif = ruang.startswith("HSV") and mode.startswith("Otomatis")
    label_metrik = "% Area Sebaran Bercak" if is_adaptif else "% Luas Area Cacat"
    st.subheader(f"Batas Penentuan Kondisi ({label_metrik})")
    t1 = st.slider("Batas Sehat → Gejala Ringan", 0.5, 25.0, step=0.5, key="sb_t1")
    t2 = st.slider("Batas Gejala Ringan → Sakit Berat", 5.0, 60.0, step=0.5, key="sb_t2")
    if t2 <= t1:
        st.warning("Batas Sakit Berat harus lebih besar dari batas Gejala Ringan.")

opsi = Opsi(
    ruang_warna="HSV" if ruang.startswith("HSV") else "RGB",
    mode_gejala="adaptif" if mode.startswith("Otomatis") else "tetap",
    gunakan_clahe=use_clahe,
    gunakan_morfologi=use_morf,
    gunakan_region=use_reg,
    min_area_lesi=min_area,
    deteksi_putih=putih,
    t_ringan=t1,
    t_berat=t2,
)

st.title("🥭 Deteksi Kondisi Daun Mangga")
st.caption("Kelompok Cruella · Tugas Besar Pengolahan Citra Digital (IF25-40410) · ITERA")

tab_deteksi, tab_eval, tab_info = st.tabs(["🔍 Cek Foto Daun", "📊 Uji Akurasi & Kalibrasi", "ℹ️ Cara Kerja"])

# ------------------------------------------------------------------ tab deteksi
with tab_deteksi:
    sumber = st.radio("Pilih cara memasukkan foto:", ["Unggah Foto", "Ambil dari Kamera"], horizontal=True)
    up = (
        st.file_uploader("Masukkan foto 1 helai daun mangga di atas kertas putih polos", type=["jpg", "jpeg", "png"])
        if sumber == "Unggah Foto"
        else st.camera_input("Arahkan kamera ke daun mangga")
    )

    if up is None:
        st.info("Silakan unggah foto daun mangga (1 helai daun di atas kertas HVS putih dengan cahaya merata) untuk mulai memeriksa.")
    else:
        img = decode(up.getvalue())
        if img is None:
            st.error("Foto tidak bisa dibaca. Coba unggah file gambar lain (.jpg atau .png).")
        else:
            res = analisis_daun(img, opsi)
            if res["luas_daun_px"] < 1500:
                st.warning("Daun tidak terlihat jelas. Pastikan posisi daun memenuhi sebagian besar foto dengan latar kertas putih polos.")

            c0, c1, c2, c3, c4 = st.columns([1.6, 1, 1, 1, 1])
            with c0:
                badge(res["kelas"], res["label"])
            c1.metric("Area Sebaran Bercak", f"{res['rasio_sebaran']:.2f}%")
            c2.metric("Luas Bercak Asli", f"{res['rasio_gejala']:.2f}%")
            c3.metric("Kering/Gelap • Kuning", f"{res['rasio_nekrosis']:.1f}% • {res['rasio_kuning']:.1f}%")
            c4.metric(
                "Kecepatan Proses",
                f"{res['waktu_ms']:.0f} ms",
                delta="Cepat (≤ 3 dtk)" if res["waktu_ms"] <= 3000 else "Lambat (> 3 dtk)",
                delta_color="off",
            )

            skor_aktif = res["rasio_sebaran"] if is_adaptif else res["rasio_gejala"]
            skala = max(t2 * 1.5, skor_aktif * 1.1, 1.0)
            st.progress(
                min(skor_aktif / skala, 1.0),
                text=f"Skor Daun Ini: {skor_aktif:.2f}%  |  Batas Ringan = {t1:.2f}%  |  Batas Berat = {t2:.2f}%",
            )

            st.subheader("Langkah-Langkah Pemrosesan Gambar")
            T = res["tahap"]
            r1 = st.columns(4)
            r1[0].image(T["input"], caption="1. Foto Asli", use_container_width=True)
            r1[1].image(
                T["praproses"],
                caption="2. Hasil Perataan Cahaya" if use_clahe else "2. Foto Dihaluskan",
                use_container_width=True,
            )
            r1[2].image(T["mask_daun_mentah"], caption="3. Pemisahan Awal Daun & Kertas", use_container_width=True)
            r1[3].image(T["mask_daun"], caption="4. Bentuk Daun Bersih (Final)", use_container_width=True)
            r2 = st.columns(4)
            r2[0].image(T["mask_gejala_mentah"], caption="5. Bercak Terdeteksi (Awal)", use_container_width=True)
            r2[1].image(T["mask_sebaran"], caption=f"6. Area Sebaran Bercak ({res['rasio_sebaran']:.1f}%)", use_container_width=True)
            r2[2].image(T["peta_region"], caption=f"7. Penomoran Tiap Bercak ({res['jumlah_region']} titik)", use_container_width=True)
            r2[3].image(T["overlay"], caption="8. Hasil Akhir (Kuning = Menguning, Merah = Bercak/Kering)", use_container_width=True)

            with st.expander("Lihat Daftar Ukuran Tiap Bercak"):
                if res["regions"]:
                    df_reg = pd.DataFrame(res["regions"]).sort_values("luas_px", ascending=False).rename(
                        columns={
                            "id": "Nomor Bercak",
                            "luas_px": "Luas (piksel)",
                            "persen_daun": "Persen dari Daun (%)",
                            "x": "Posisi X",
                            "y": "Posisi Y",
                            "lebar": "Lebar",
                            "tinggi": "Tinggi",
                        }
                    )
                    st.dataframe(df_reg, hide_index=True, use_container_width=True)
                else:
                    st.write("Tidak ada bercak penyakit yang ditemukan.")
                if res["referensi"]["h_ref"] is not None:
                    st.caption(
                        f"Patokan warna daun sehat pada foto ini: Hue = {res['referensi']['h_ref']:.0f}, "
                        f"Kecerahan = {res['referensi']['v_ref']:.0f}. Total luas daun = {res['luas_daun_px']:,} piksel."
                    )

            ok, buf = cv2.imencode(".png", cv2.cvtColor(T["overlay"], cv2.COLOR_RGB2BGR))
            if ok:
                st.download_button("⬇️ Simpan Gambar Hasil (PNG)", buf.tobytes(), "hasil_deteksi_daun.png", "image/png")

# ------------------------------------------------------------------ tab evaluasi
with tab_eval:
    st.markdown(
        "Uji seberapa tepat sistem membaca **60 foto daun** dari dataset kelompok dibandingkan dengan label asli."
    )
    c1, c2 = st.columns(2)
    img_dir = c1.text_input("Folder Foto Asli", "Dataset_Final")
    mask_root = c2.text_input("Folder Label Asli (berisi sehat/, gejala_ringan/, sakit_berat/)", "Dataset_primer_labeled")

    @st.cache_data(show_spinner=False)
    def hitung_fitur(img_dir, mask_root, opsi_dict):
        rows, hilang = muat_dataset(img_dir, mask_root)
        o = Opsi(**opsi_dict)
        out = []
        for r in rows:
            img = cv2.imread(r["img_path"])
            res = analisis_daun(img, o, ukuran_tetap=(512, 512))
            iou, dice = iou_dice(res["tahap"]["mask_daun"], baca_gt_mask(r["mask_path"]))
            skor = res["rasio_sebaran"] if (o.ruang_warna == "HSV" and o.mode_gejala == "adaptif" and o.gunakan_morfologi) else res["rasio_gejala"]
            out.append(
                {
                    **{k: r[k] for k in ("stem", "ground_truth", "img_path", "mask_path")},
                    "rasio": skor,
                    "rasio_gejala": res["rasio_gejala"],
                    "rasio_nekrosis": res["rasio_nekrosis"],
                    "iou": iou,
                    "dice": dice,
                    "waktu_ms": res["waktu_ms"],
                }
            )
        return pd.DataFrame(out), hilang

    if st.button("▶️ Mulai Uji Akurasi", type="primary"):
        if not (os.path.isdir(img_dir) and os.path.isdir(mask_root)):
            st.error("Folder tidak ditemukan. Pastikan nama folder sudah benar.")
        else:
            with st.spinner("Sedang memeriksa seluruh foto..."):
                df, hilang = hitung_fitur(img_dir, mask_root, opsi.dict())
            st.session_state["df_eval"] = df
            if hilang:
                st.warning(f"Ada {len(hilang)} label yang tidak punya pasangan foto: {hilang}")

    df = st.session_state.get("df_eval")
    if df is not None and len(df):
        def accuracy_score(y_true, y_pred):
            yt, yp = np.asarray(y_true), np.asarray(y_pred)
            return float(np.mean(yt == yp)) if len(yt) else 0.0

        def confusion_matrix(y_true, y_pred, labels):
            lbl_to_idx = {l: i for i, l in enumerate(labels)}
            cm_arr = np.zeros((len(labels), len(labels)), dtype=int)
            for yt, yp in zip(y_true, y_pred):
                if yt in lbl_to_idx and yp in lbl_to_idx:
                    cm_arr[lbl_to_idx[yt], lbl_to_idx[yp]] += 1
            return cm_arr

        def f1_score(y_true, y_pred, average="macro", zero_division=0):
            f1s = []
            for k in KELAS_URUTAN:
                tp = sum((a == k and b == k) for a, b in zip(y_true, y_pred))
                fp = sum((a != k and b == k) for a, b in zip(y_true, y_pred))
                fn = sum((a == k and b != k) for a, b in zip(y_true, y_pred))
                denom = 2 * tp + fp + fn
                f1s.append((2.0 * tp / denom) if denom > 0 else float(zero_division))
            return float(np.mean(f1s)) if f1s else 0.0

        df = df.copy()
        df["split"] = "Tuning"
        rng_split = np.random.default_rng(42)
        for kls in KELAS_URUTAN:
            idxs = df[df["ground_truth"] == kls].index.to_numpy().copy()
            rng_split.shuffle(idxs)
            n_test = int(np.ceil(len(idxs) / 2)) if kls == "sakit_berat" else len(idxs) // 2
            df.loc[idxs[:n_test], "split"] = "Test"
        use_nek = opsi.ruang_warna == "HSV" and opsi.mode_gejala == "adaptif"
        df["prediksi"] = [
            klasifikasi(r, t1, t2, rasio_nekrosis=rn if use_nek else 0.0)
            for r, rn in zip(df["rasio"], df["rasio_nekrosis"])
        ]

        st.subheader("🖼️ Lihat Hasil Deteksi Tiap Foto")
        df_vis = df.copy()
        df_vis["cocok"] = df_vis["ground_truth"] == df_vis["prediksi"]
        filter_vis = st.radio(
            "Tampilkan foto:",
            ["Semua", "Tebakan Benar", "Tebakan Salah"],
            horizontal=True,
        )
        if filter_vis == "Tebakan Benar":
            df_vis = df_vis[df_vis["cocok"]]
        elif filter_vis == "Tebakan Salah":
            df_vis = df_vis[~df_vis["cocok"]]

        if df_vis.empty:
            st.info("Tidak ada foto yang cocok dengan pilihan filter ini.")
        else:
            df_vis = df_vis.reset_index(drop=True)
            pilihan_idx = st.selectbox(
                f"Pilih foto untuk dilihat prosesnya ({len(df_vis)} foto):",
                options=range(len(df_vis)),
                format_func=lambda i: (
                    f"{df_vis.loc[i, 'stem']}  |  Asli: {LABEL_TAMPIL[df_vis.loc[i, 'ground_truth']]}  |  "
                    f"Tebakan Sistem: {LABEL_TAMPIL[df_vis.loc[i, 'prediksi']]}  "
                    f"({'Benar' if df_vis.loc[i, 'cocok'] else 'Salah'})"
                ),
            )
            baris_aktif = df_vis.loc[pilihan_idx]
            img_eval = cv2.imread(baris_aktif["img_path"])
            if img_eval is not None:
                res_eval = analisis_daun(img_eval, opsi, ukuran_tetap=(512, 512))
                gt_mask_eval = baca_gt_mask(baris_aktif["mask_path"], ukuran=(512, 512))
                iou_v, dice_v = iou_dice(res_eval["tahap"]["mask_daun"], gt_mask_eval)

                m0, m1, m2, m3, m4 = st.columns([1.4, 1, 1, 1, 1])
                with m0:
                    badge(res_eval["kelas"], res_eval["label"])
                m1.metric(
                    "Label Asli",
                    LABEL_TAMPIL[baris_aktif["ground_truth"]],
                    delta="Benar" if baris_aktif["cocok"] else "Salah",
                    delta_color="normal" if baris_aktif["cocok"] else "inverse",
                )
                m2.metric("Area Sebaran", f"{res_eval['rasio_sebaran']:.2f}%")
                m3.metric("Luas Bercak", f"{res_eval['rasio_gejala']:.2f}%")
                m4.metric("Ketepatan Bentuk (IoU / Dice)", f"{iou_v:.3f} / {dice_v:.3f}")

                Te = res_eval["tahap"]
                er1 = st.columns(4)
                er1[0].image(Te["input"], caption="1. Foto Asli", use_container_width=True)
                er1[1].image(
                    Te["praproses"],
                    caption="2. Hasil Perataan Cahaya" if use_clahe else "2. Foto Dihaluskan",
                    use_container_width=True,
                )
                er1[2].image(Te["mask_daun_mentah"], caption="3. Pemisahan Awal Daun & Kertas", use_container_width=True)
                er1[3].image(Te["mask_daun"], caption="4. Bentuk Daun Bersih (Final)", use_container_width=True)

                er2 = st.columns(4)
                er2[0].image(Te["mask_gejala_mentah"], caption="5. Bercak Terdeteksi (Awal)", use_container_width=True)
                er2[1].image(Te["mask_sebaran"], caption=f"6. Area Sebaran ({res_eval['rasio_sebaran']:.1f}%)", use_container_width=True)
                er2[2].image(Te["peta_region"], caption=f"7. Penomoran Bercak ({res_eval['jumlah_region']} titik)", use_container_width=True)
                er2[3].image(Te["overlay"], caption="8. Hasil Akhir (Kuning = Menguning, Merah = Bercak/Kering)", use_container_width=True)

                pred_b = Te["mask_daun"] > 0
                gt_b = gt_mask_eval > 0
                peta_diff = np.zeros((512, 512, 3), dtype=np.uint8)
                peta_diff[pred_b & gt_b] = [46, 204, 113]
                peta_diff[pred_b & (~gt_b)] = [52, 152, 219]
                peta_diff[(~pred_b) & gt_b] = [231, 76, 60]

                gt_rgb_vis = cv2.cvtColor(
                    cv2.resize(cv2.imread(baris_aktif["mask_path"]), (512, 512), interpolation=cv2.INTER_NEAREST),
                    cv2.COLOR_BGR2RGB,
                )
                ec1, ec2, ec3 = st.columns(3)
                ec1.image(gt_rgb_vis, caption="Label Asli dari Roboflow", use_container_width=True)
                ec2.image(gt_mask_eval, caption="Bentuk Daun Asli (Hitam-Putih)", use_container_width=True)
                ec3.image(peta_diff, caption="Perbandingan Daun (Hijau=Pas, Biru=Berlebih, Merah=Kurang)", use_container_width=True)

        st.divider()
        def ringkas(d):
            return {
                "Jumlah Foto": len(d),
                "Ketepatan Bentuk (IoU)": round(d["iou"].mean(), 4),
                "Dice Score": round(d["dice"].mean(), 4),
                "Akurasi (%)": round(accuracy_score(d["ground_truth"], d["prediksi"]) * 100, 2),
                "Macro-F1": round(f1_score(d["ground_truth"], d["prediksi"], average="macro", zero_division=0), 4),
                "Waktu Rata-rata (ms)": round(d["waktu_ms"].mean(), 1),
            }

        tabel = pd.DataFrame(
            {
                "Data Uji (Hold-out Test)": ringkas(df[df.split == "Test"]),
                "Data Kalibrasi (Tuning)": ringkas(df[df.split == "Tuning"]),
                "Seluruh Data (60 Foto)": ringkas(df),
            }
        ).T
        st.subheader(f"Ringkasan Hasil Uji (Batas Ringan = {t1:.2f}%, Batas Berat = {t2:.2f}%)")
        st.dataframe(tabel, use_container_width=True)
        st.caption("Target laporan: IoU ≥ 0,85 · Akurasi ≥ 80% · Macro-F1 ≥ 0,75 · Kecepatan ≤ 3 detik.")

        dt = df[df.split == "Test"]
        cm = pd.DataFrame(
            confusion_matrix(dt["ground_truth"], dt["prediksi"], labels=KELAS_URUTAN),
            index=[f"Asli: {LABEL_TAMPIL[k]}" for k in KELAS_URUTAN],
            columns=[f"Tebakan: {LABEL_TAMPIL[k]}" for k in KELAS_URUTAN],
        )
        st.write("Tabel Perbandingan Tebakan vs Label Asli (Data Uji)")
        st.dataframe(cm, use_container_width=True)

        st.write("Rata-rata Skor Sebaran per Kondisi (%)")
        st.dataframe(
            df.groupby("ground_truth")["rasio"].describe()[["count", "mean", "min", "50%", "max"]].loc[KELAS_URUTAN].round(2),
            use_container_width=True,
        )

        st.subheader("Cari Batas T1/T2 Terbaik Otomatis")
        if st.button("🔎 Cari Batas Paling Tepat"):
            dtu = df[df.split == "Tuning"]
            best = (-1, -1, T_RINGAN_DEFAULT, T_BERAT_DEFAULT)
            for a in np.arange(2.0, 20.0, 0.5):
                for b in np.arange(a + 4.0, 45.0, 0.5):
                    p = [
                        klasifikasi(r, a, b, rasio_nekrosis=rn if use_nek else 0.0)
                        for r, rn in zip(dtu["rasio"], dtu["rasio_nekrosis"])
                    ]
                    f = f1_score(dtu["ground_truth"], p, average="macro", zero_division=0)
                    ac = accuracy_score(dtu["ground_truth"], p)
                    if (f, ac) > best[:2]:
                        best = (f, ac, float(a), float(b))
            pt = [
                klasifikasi(r, best[2], best[3], rasio_nekrosis=rn if use_nek else 0.0)
                for r, rn in zip(dt["rasio"], dt["rasio_nekrosis"])
            ]
            st.success(
                f"Batas optimal ditemukan: Ringan = {best[2]:.2f}%, Berat = {best[3]:.2f}% (Macro-F1 Kalibrasi = {best[0]:.3f}). "
                f"Pada Data Uji: Akurasi {accuracy_score(dt['ground_truth'], pt)*100:.1f}%, "
                f"Macro-F1 {f1_score(dt['ground_truth'], pt, average='macro', zero_division=0):.3f}."
            )
        st.download_button("⬇️ Unduh Laporan Uji (CSV)", df.to_csv(index=False).encode(), "hasil_evaluasi.csv", "text/csv")

# ------------------------------------------------------------------ tab info
with tab_info:
    st.markdown(
        """
### Cara Kerja Aplikasi (Tanpa AI / Deep Learning)
Aplikasi ini menilai kondisi daun mangga murni menggunakan aturan warna dan bentuk gambar:
1. **Merapikan Ukuran & Cahaya:** Foto diubah ke ukuran standar (512 piksel), lalu pencahayaannya diratakan agar bayangan kertas tidak mengganggu.
2. **Memisahkan Daun dari Kertas:** Sistem mengenali kertas HVS putih sebagai latar belakang dan mengambil satu objek daun yang paling besar.
3. **Mencari Bagian Daun yang Sakit:** Di dalam area daun, sistem mencari:
   - Warna **kuning** (daun menguning / klorosis).
   - Warna **cokelat atau hitam pekat** (bercak kering atau embun jelaga).
   - Warna **putih pucat** (jamur tepung) dan titik bercak kecil, sambil membuang garis tulang daun agar tidak salah dihitung.
4. **Menghitung Sebaran & Memberi Nomor:** Tiap bercak diberi nomor (`#1`, `#2`, dst.), lalu dihitung seberapa luas sebarannya di seluruh daun.
5. **Menentukan Kondisi (Zona Sebaran Morfologi):**
   - **Sehat:** Area sebaran bercak `< 12%` (daun hijau bersih atau hanya sedikit pantulan/noise ringan).
   - **Gejala Ringan:** Area sebaran bercak `12% – < 28%` (bercak putih/kuning/cokelat atau embun jelaga tipis di sebagian daun).
   - **Sakit Berat:** Area sebaran bercak `>= 28%`, atau luas bercak nekrosis cokelat/hitam pekat `>= 8%`.

**Tips Foto Terbaik:** Gunakan 1 helai daun mangga dewasa di atas kertas HVS putih polos dengan cahaya merata (tidak ada bayangan tajam).
"""
    )