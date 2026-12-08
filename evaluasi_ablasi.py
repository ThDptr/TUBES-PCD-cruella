import cv2
import numpy as np
from pipeline import (
    analisis_daun_mangga,
    ekstrak_mask_roboflow,
    hitung_iou_dice,
    indeks_dataset_primer,
    pastikan_bgr_3channel,
)

# 1. PARAMETER KALIBRASI (Sudah diubah ke versi hosting: 0.20%, 5.50%, 5 px)
T_RINGAN = 0.20
T_BERAT = 5.50
MIN_AREA = 5


def klasifikasi_rasio(rasio, t_ringan=T_RINGAN, t_berat=T_BERAT):
    if rasio < t_ringan:
        return "sehat"
    elif rasio < t_berat:
        return "gejala_ringan"
    return "sakit_berat"


def jalankan_varian_ablation(img_bgr, mode):
    """
    Menjalankan variasi pipeline untuk kebutuhan tabel Studi Ablasi:
    - baseline   : RGB klasik tanpa CLAHE, tanpa HSV, tanpa Morfologi, tanpa CCL
    - tanpa_clahe: Tanpa normalisasi CIELAB CLAHE
    - tanpa_hsv  : Tanpa konversi ruang warna HSV (segmentasi langsung di RGB)
    - tanpa_morf : Tanpa Morphological Closing & Opening
    - tanpa_ccl  : Tanpa isolasi komponen utama daun & filter luas minimum region
    """
    img_bgr = pastikan_bgr_3channel(img_bgr)
    img_resized = cv2.resize(img_bgr, (512, 512), interpolation=cv2.INTER_AREA)

    # 1. Pra-pemrosesan (CLAHE vs Tanpa CLAHE)
    if mode in ("baseline", "tanpa_clahe"):
        img_proc = img_resized if mode == "baseline" else cv2.GaussianBlur(img_resized, (5, 5), 0)
    else:
        lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_clahe = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        img_proc = cv2.GaussianBlur(img_clahe, (5, 5), 0)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # 2. Segmentasi Daun & Gejala (RGB vs HSV)
    if mode in ("baseline", "tanpa_hsv"):
        b, g, r = cv2.split(img_proc)
        max_rgb = np.maximum(np.maximum(r, g), b)
        min_rgb = np.minimum(np.minimum(r, g), b)
        diff_rgb = max_rgb.astype(np.int16) - min_rgb.astype(np.int16)

        mask_leaf_raw = ((diff_rgb >= 38) | ((max_rgb < 75) & (diff_rgb >= 15))).astype(np.uint8) * 255
    else:
        hsv = cv2.cvtColor(img_proc, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        mask_leaf_raw = ((s >= 38) | ((v < 65) & (s >= 15))).astype(np.uint8) * 255

    # 3. Morfologi Daun (Morfologi vs Tanpa Morfologi)
    if mode in ("baseline", "tanpa_morf"):
        mask_leaf_morf = mask_leaf_raw
    else:
        mask_leaf_close = cv2.morphologyEx(mask_leaf_raw, cv2.MORPH_CLOSE, k_close)
        mask_leaf_morf = cv2.morphologyEx(mask_leaf_close, cv2.MORPH_OPEN, k_open)

    # 4. Region Labeling / CCL Daun (CCL vs Tanpa CCL)
    if mode in ("baseline", "tanpa_ccl"):
        mask_leaf_final = mask_leaf_morf
    else:
        num_l, labels_l, stats_l, _ = cv2.connectedComponentsWithStats(mask_leaf_morf, connectivity=8)
        mask_leaf_final = np.zeros_like(mask_leaf_morf)
        if num_l > 1:
            largest_id = 1 + int(np.argmax(stats_l[1:, cv2.CC_STAT_AREA]))
            mask_leaf_final[labels_l == largest_id] = 255
            contours_leaf, _ = cv2.findContours(mask_leaf_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(mask_leaf_final, contours_leaf, -1, 255, thickness=cv2.FILLED)

    # 5. Segmentasi Gejala di dalam Daun
    if mode in ("baseline", "tanpa_hsv"):
        b, g, r = cv2.split(img_proc)
        r_i, g_i, b_i = r.astype(np.int16), g.astype(np.int16), b.astype(np.int16)
        hijau_sehat = (g_i > r_i + 8) & (g_i > b_i + 8) & (g_i >= 35)
        klorosis = (r_i >= 110) & (g_i >= 100) & (b_i < 85) & (~hijau_sehat)
        cokelat = (r_i > g_i + 15) & (r_i > b_i + 15) & (r_i <= 175) & (~hijau_sehat)
        hitam = (r_i < 65) & (g_i < 65) & (b_i < 65) & (~hijau_sehat)
        mask_gejala_raw = ((klorosis | cokelat | hitam).astype(np.uint8) * 255)
        mask_gejala_raw = cv2.bitwise_and(mask_gejala_raw, mask_leaf_final)
    else:
        hsv = cv2.cvtColor(img_proc, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        hijau_sehat = (h >= 33) & (h <= 88) & (s >= 45) & (v >= 32)
        klorosis = (h >= 14) & (h <= 31) & (s >= 50) & (v >= 70)
        cokelat = ((h <= 20) | (h >= 165)) & (s >= 45) & (v >= 25) & (v <= 165)
        hitam = (v < 60) & (~hijau_sehat)
        mask_gejala_raw = ((klorosis | cokelat | hitam).astype(np.uint8) * 255)
        mask_gejala_raw = cv2.bitwise_and(mask_gejala_raw, mask_leaf_final)

    # 6. Morfologi Gejala
    if mode in ("baseline", "tanpa_morf"):
        mask_gejala_morf = mask_gejala_raw
    else:
        mask_gejala_morf = cv2.morphologyEx(mask_gejala_raw, cv2.MORPH_OPEN, k_open)

    # 7. Filter Luas Minimum Region (CCL) Gejala
    if mode in ("baseline", "tanpa_ccl"):
        mask_gejala_final = mask_gejala_morf
    else:
        num_g, labels_g, stats_g, _ = cv2.connectedComponentsWithStats(mask_gejala_morf, connectivity=8)
        mask_gejala_final = np.zeros_like(mask_gejala_morf)
        for cid in range(1, num_g):
            if int(stats_g[cid, cv2.CC_STAT_AREA]) >= MIN_AREA:
                mask_gejala_final[labels_g == cid] = 255

    luas_daun = int(np.sum(mask_leaf_final > 0))
    luas_gejala = int(np.sum(mask_gejala_final > 0))
    rasio = (luas_gejala / luas_daun * 100.0) if luas_daun > 0 else 0.0
    kelas = klasifikasi_rasio(rasio)

    return mask_leaf_final, mask_gejala_final, kelas


# 2. PENGAMBILAN 30 CITRA HOLD-OUT (Sudah diubah menjadi tepat 10 per kelas)
def ambil_holdout_30_citra():
    """
    Mengambil 30 citra Hold-out Test Set secara berimbang (10 citra per kelas)
    dari Dataset_Final.
    """
    semua = indeks_dataset_primer("Dataset_Final", "Dataset_primer_labeled")
    per_kelas = {"sehat": [], "gejala_ringan": [], "sakit_berat": []}
    for item in semua:
        if item["kelas_gt"] in per_kelas and item["path_gt"] is not None:
            per_kelas[item["kelas_gt"]].append(item)

    holdout = []
    for k in ["sehat", "gejala_ringan", "sakit_berat"]:
        daftar_k = per_kelas[k]
        holdout.extend(daftar_k[-10:])  # Tepat 10 citra terakhir per kelas = 30 citra
    return holdout


def hitung_macro_f1(y_true, y_pred):
    kelas_list = ["sehat", "gejala_ringan", "sakit_berat"]
    f1_scores = []
    for k in kelas_list:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == k and yp == k)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != k and yp == k)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == k and yp != k)
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1_scores))


def main():
    holdout = ambil_holdout_30_citra()
    print(f"Jumlah Hold-out Test Set: {len(holdout)} citra")
    print(f"Parameter aktif: T_RINGAN={T_RINGAN}%, T_BERAT={T_BERAT}%, MIN_AREA={MIN_AREA} px\n")

    skenario_list = [
        ("Baseline (RGB Klasik)", "baseline"),
        ("Metode Usulan (Lengkap)", "lengkap"),
        ("Ablasi 1: Tanpa CLAHE (Normalisasi)", "tanpa_clahe"),
        ("Ablasi 2: Tanpa HSV (Pakai RGB)", "tanpa_hsv"),
        ("Ablasi 3: Tanpa Morphological Filtering", "tanpa_morf"),
        ("Ablasi 4: Tanpa Region Labeling (CCL)", "tanpa_ccl"),
    ]

    header = f"{'Skenario':<40} | {'Mean IoU':<8} | {'Mean Dice':<9} | {'Akurasi (%)':<11} | {'Macro-F1':<8}"
    print(header)
    print("-" * len(header))

    for nama_skenario, mode in skenario_list:
        iou_list, dice_list = [], []
        y_true, y_pred = [], []

        for item in holdout:
            img_bgr = cv2.imread(item["path_citra"])
            gt_bgr = cv2.imread(item["path_gt"])
            mask_gt_leaf, _, _ = ekstrak_mask_roboflow(gt_bgr, (512, 512))

            if mode == "lengkap":
                res = analisis_daun_mangga(
                    img_bgr,
                    t_ringan=T_RINGAN,
                    t_berat=T_BERAT,
                    min_lesion_area=MIN_AREA,
                )
                mask_pred_leaf = res["mask_leaf"]
                pred_kelas = res["kelas"]
            else:
                mask_pred_leaf, _, pred_kelas = jalankan_varian_ablation(img_bgr, mode)

            iou, dice = hitung_iou_dice(mask_pred_leaf, mask_gt_leaf)
            iou_list.append(iou)
            dice_list.append(dice)
            y_true.append(item["kelas_gt"])
            y_pred.append(pred_kelas)

        mean_iou = float(np.mean(iou_list))
        mean_dice = float(np.mean(dice_list))
        akurasi = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true) * 100.0
        macro_f1 = hitung_macro_f1(y_true, y_pred)

        print(
            f"{nama_skenario:<40} | {mean_iou:<8.4f} | {mean_dice:<9.4f} | {akurasi:<10.2f}% | {macro_f1:<8.4f}"
        )


if __name__ == "__main__":
    main()