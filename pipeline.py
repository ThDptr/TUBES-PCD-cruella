import cv2
import numpy as np
from pathlib import Path

# Threshold default terkalibrasi (selaras dengan filter mask_hijau_sehat)
BEST_T_RINGAN = 2.5000
BEST_T_BERAT = 9.0000
DEFAULT_MIN_AREA = 35

LABEL_TAMPIL = {
    "sehat": "Sehat",
    "gejala_ringan": "Gejala Ringan",
    "sakit_berat": "Sakit Berat"
}

EKSTENSI_CITRA = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def pastikan_bgr_3channel(img):
    """Memastikan citra input selalu 3-channel BGR uint8 (menangani Grayscale & BGRA)."""
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def indeks_dataset_primer(
    folder_citra="Dataset_Final",
    folder_labeled="Dataset_primer_labeled"
):
    """
    Memindai Dataset_Final (daun_001..daun_060) dan mencocokkannya dengan
    masker ground truth di Dataset_primer_labeled/{sehat, gejala_ringan, sakit_berat}.
    """
    base_dir = Path(__file__).resolve().parent
    dir_citra = base_dir / folder_citra
    dir_labeled = base_dir / folder_labeled

    peta_gt = {}
    if dir_labeled.exists() and dir_labeled.is_dir():
        for kelas_key in ["sehat", "gejala_ringan", "sakit_berat"]:
            sub_dir = dir_labeled / kelas_key
            if sub_dir.exists() and sub_dir.is_dir():
                for fp in sorted(sub_dir.iterdir()):
                    if fp.is_file() and fp.suffix.lower() in EKSTENSI_CITRA:
                        peta_gt[fp.stem.lower()] = (kelas_key, str(fp))

    daftar = []
    if dir_citra.exists() and dir_citra.is_dir():
        for fp in sorted(dir_citra.iterdir()):
            if fp.is_file() and fp.suffix.lower() in EKSTENSI_CITRA:
                stem_key = fp.stem.lower()
                kelas_gt, path_gt = peta_gt.get(stem_key, (None, None))
                daftar.append({
                    "id": fp.stem,
                    "nama": fp.name,
                    "path_citra": str(fp),
                    "kelas_gt": kelas_gt,
                    "label_gt": LABEL_TAMPIL.get(kelas_gt, "Tidak Diketahui"),
                    "path_gt": path_gt
                })
    return daftar


def ekstrak_mask_roboflow(mask_bgr, ukuran=(512, 512)):
    """
    Mengonversi citra masker poligon Roboflow (latar gelap ~RGB(18,18,18),
    daun hijau, gejala ringan kuning, gejala berat merah) menjadi:
    - mask_gt_leaf (biner 0/255 seluruh objek daun)
    - mask_gt_gejala (biner 0/255 area poligon gejala kuning/merah)
    - vis_gt_resized (citra masker Roboflow 512x512 BGR untuk visualisasi)
    """
    mask_bgr = pastikan_bgr_3channel(mask_bgr)
    gt_resized = cv2.resize(mask_bgr, ukuran, interpolation=cv2.INTER_NEAREST)
    b, g, r = cv2.split(gt_resized)

    # 1. Seluruh objek daun pada ground truth (memisahkan dari latar gelap ~18,18,18)
    mask_gt_leaf = ((r > 40) | (g > 40) | (b > 40)).astype(np.uint8) * 255

    # 2. Area gejala beranotasi kuning/oranye atau merah pada Roboflow
    is_kuning = (r > 125) & (g > 115) & (b < 115)
    is_merah = (r > 125) & (g < 115) & (b < 115)
    mask_gt_gejala = (is_kuning | is_merah).astype(np.uint8) * 255

    return mask_gt_leaf, mask_gt_gejala, gt_resized


def hitung_iou_dice(mask_pred, mask_gt):
    """
    Menghitung Intersection over Union (IoU) dan Dice Coefficient antara dua mask biner.
    Jika keduanya kosong (misal daun sehat tanpa bercak), mengembalikan nilai sempurna 1.0.
    """
    pred_bool = mask_pred > 0
    gt_bool = mask_gt > 0

    inter = int(np.logical_and(pred_bool, gt_bool).sum())
    union = int(np.logical_or(pred_bool, gt_bool).sum())
    total_px = int(pred_bool.sum() + gt_bool.sum())

    if union == 0:
        return 1.0, 1.0

    iou = inter / union
    dice = (2.0 * inter) / total_px if total_px > 0 else 1.0
    return round(float(iou), 4), round(float(dice), 4)


def analisis_daun_mangga(
    img_bgr,
    t_ringan=BEST_T_RINGAN,
    t_berat=BEST_T_BERAT,
    min_lesion_area=DEFAULT_MIN_AREA,
    gt_mask_bgr=None,
    kelas_gt=None
):
    """
    Pipeline lengkap Pengolahan Citra Digital untuk deteksi, klasifikasi,
    dan validasi kuantitatif (IoU & Dice vs Ground Truth Roboflow).
    """
    img_bgr = pastikan_bgr_3channel(img_bgr)

    # =========================================================================
    # TAHAP 1: STANDARISASI UKURAN & PRA-PEMROSESAN (CIELAB CLAHE + BLUR)
    # =========================================================================
    img_resized = cv2.resize(img_bgr, (512, 512), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
    l_before, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_after = clahe.apply(l_before)

    img_clahe = cv2.cvtColor(cv2.merge([l_after, a, b]), cv2.COLOR_LAB2BGR)
    img_blur = cv2.GaussianBlur(img_clahe, (5, 5), 0)

    # =========================================================================
    # TAHAP 2: KONVERSI RUANG WARNA HSV & DEKOMPOSISI KANAL
    # =========================================================================
    hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    hsv_hue_pure = np.stack([h, np.full_like(h, 255), np.full_like(h, 255)], axis=-1)
    vis_hue_spektrum = cv2.cvtColor(hsv_hue_pure, cv2.COLOR_HSV2BGR)

    # =========================================================================
    # TAHAP 3: SEGMENTASI DAUN (THRESHOLDING AWAL -> MORFOLOGI -> CCA)
    # =========================================================================
    mask_leaf_raw = ((s >= 38) | ((v < 65) & (s >= 15))).astype(np.uint8) * 255

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    mask_leaf_close = cv2.morphologyEx(mask_leaf_raw, cv2.MORPH_CLOSE, k_close)
    mask_leaf_open = cv2.morphologyEx(mask_leaf_close, cv2.MORPH_OPEN, k_open)

    num_l, labels_l, stats_l, _ = cv2.connectedComponentsWithStats(
        mask_leaf_open, connectivity=8
    )
    total_komponen_daun_raw = max(0, num_l - 1)

    mask_leaf_final = np.zeros_like(mask_leaf_open)
    if num_l > 1:
        largest_id = 1 + int(np.argmax(stats_l[1:, cv2.CC_STAT_AREA]))
        mask_leaf_final[labels_l == largest_id] = 255
        contours_leaf, _ = cv2.findContours(
            mask_leaf_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(mask_leaf_final, contours_leaf, -1, 255, thickness=cv2.FILLED)

    # =========================================================================
    # TAHAP 4: SEGMENTASI GEJALA PENYAKIT DI DALAM AREA DAUN
    # =========================================================================
    # Mengecualikan jaringan hijau sehat (termasuk hijau tua berklorofil tinggi)
    mask_hijau_sehat_raw = ((h >= 33) & (h <= 88) & (s >= 45) & (v >= 32)).astype(np.uint8) * 255
    mask_hijau_sehat = cv2.bitwise_and(mask_hijau_sehat_raw, mask_leaf_final)

    # 4a. Klorosis (menguning)
    mask_klorosis_raw = ((h >= 14) & (h <= 31) & (s >= 50) & (v >= 70)).astype(np.uint8) * 255
    mask_klorosis = cv2.bitwise_and(mask_klorosis_raw, mask_leaf_final)

    # 4b. Nekrosis Cokelat / Kemerahan (mencakup ujung spektrum merah H >= 165)
    mask_cokelat_raw = (((h <= 20) | (h >= 165)) & (s >= 45) & (v >= 25) & (v <= 165)).astype(np.uint8) * 255
    mask_cokelat = cv2.bitwise_and(mask_cokelat_raw, mask_leaf_final)

    # 4c. Nekrosis Hitam / Gelap (non-hijau sehat)
    mask_hitam_raw = ((v < 60) & (mask_hijau_sehat_raw == 0)).astype(np.uint8) * 255
    mask_hitam = cv2.bitwise_and(mask_hitam_raw, mask_leaf_final)

    mask_nekrosis = cv2.bitwise_or(mask_cokelat, mask_hitam)
    mask_gejala_raw = cv2.bitwise_or(mask_klorosis, mask_nekrosis)
    mask_gejala_open = cv2.morphologyEx(mask_gejala_raw, cv2.MORPH_OPEN, k_open)

    # =========================================================================
    # TAHAP 5: REGION LABELING (CCA) GEJALA BERCAK & VISUALISASI
    # =========================================================================
    num_g, labels_g, stats_g, centroids_g = cv2.connectedComponentsWithStats(
        mask_gejala_open, connectivity=8
    )
    total_bercak_raw = max(0, num_g - 1)

    mask_gejala_final = np.zeros_like(mask_gejala_open)
    vis_cca_gejala = np.zeros_like(img_resized)
    detail_region = []

    rng = np.random.default_rng(42)
    palet_warna = rng.integers(60, 255, size=(max(num_g + 1, 2), 3), dtype=np.uint8)

    luas_daun = int(np.sum(mask_leaf_final > 0))
    jumlah_bercak = 0

    for cid in range(1, num_g):
        area = int(stats_g[cid, cv2.CC_STAT_AREA])
        if area >= min_lesion_area:
            jumlah_bercak += 1
            mask_gejala_final[labels_g == cid] = 255

            warna = palet_warna[cid].tolist()
            vis_cca_gejala[labels_g == cid] = warna

            x = int(stats_g[cid, cv2.CC_STAT_LEFT])
            y = int(stats_g[cid, cv2.CC_STAT_TOP])
            w = int(stats_g[cid, cv2.CC_STAT_WIDTH])
            h_box = int(stats_g[cid, cv2.CC_STAT_HEIGHT])
            cx, cy = centroids_g[cid]

            cv2.rectangle(vis_cca_gejala, (x, y), (x + w, y + h_box), (255, 255, 255), 1)
            cv2.putText(
                vis_cca_gejala,
                f"#{jumlah_bercak}",
                (x, max(12, y - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 255, 255),
                1,
                cv2.LINE_AA
            )

            detail_region.append({
                "id_region": jumlah_bercak,
                "luas_px": area,
                "persen_daun": round((area / luas_daun * 100.0), 3) if luas_daun > 0 else 0.0,
                "bbox": (x, y, w, h_box),
                "centroid": (round(float(cx), 1), round(float(cy), 1))
            })

    detail_region.sort(key=lambda item: item["luas_px"], reverse=True)

    # =========================================================================
    # TAHAP 6: KALKULASI METRIK, KLASIFIKASI, & VALIDASI GROUND TRUTH ROBOFLOW
    # =========================================================================
    luas_gejala = int(np.sum(mask_gejala_final > 0))
    luas_klorosis = int(np.sum(cv2.bitwise_and(mask_klorosis, mask_gejala_final) > 0))
    luas_nekrosis = int(np.sum(cv2.bitwise_and(mask_nekrosis, mask_gejala_final) > 0))
    luas_sehat_px = max(0, luas_daun - luas_gejala)

    rasio = (luas_gejala / luas_daun * 100.0) if luas_daun > 0 else 0.0
    rasio_klorosis = (luas_klorosis / luas_daun * 100.0) if luas_daun > 0 else 0.0
    rasio_nekrosis = (luas_nekrosis / luas_daun * 100.0) if luas_daun > 0 else 0.0

    if rasio < t_ringan:
        kelas = "sehat"
    elif rasio < t_berat:
        kelas = "gejala_ringan"
    else:
        kelas = "sakit_berat"

    vis_kontur = img_resized.copy()
    kontur_daun_vis, _ = cv2.findContours(mask_leaf_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kontur_gejala_vis, _ = cv2.findContours(mask_gejala_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis_kontur, kontur_daun_vis, -1, (0, 255, 0), 2)
    cv2.drawContours(vis_kontur, kontur_gejala_vis, -1, (0, 0, 255), 2)

    overlay = img_resized.copy()
    overlay[mask_gejala_final > 0] = [0, 0, 255]
    blended = cv2.addWeighted(img_resized, 0.65, overlay, 0.35, 0)

    if luas_daun > 0:
        mean_h = float(np.mean(h[mask_leaf_final > 0]))
        mean_s = float(np.mean(s[mask_leaf_final > 0]))
        mean_v = float(np.mean(v[mask_leaf_final > 0]))
    else:
        mean_h = mean_s = mean_v = 0.0

    validasi_gt = None
    if gt_mask_bgr is not None:
        mask_gt_leaf, mask_gt_gejala, vis_gt_resized = ekstrak_mask_roboflow(gt_mask_bgr, (512, 512))
        iou_daun, dice_daun = hitung_iou_dice(mask_leaf_final, mask_gt_leaf)
        iou_gejala, dice_gejala = hitung_iou_dice(mask_gejala_final, mask_gt_gejala)

        luas_gt_leaf = int(np.sum(mask_gt_leaf > 0))
        luas_gt_gejala = int(np.sum(mask_gt_gejala > 0))
        rasio_gt = (luas_gt_gejala / luas_gt_leaf * 100.0) if luas_gt_leaf > 0 else 0.0

        vis_diff_daun = np.zeros_like(img_resized)
        tp = (mask_leaf_final > 0) & (mask_gt_leaf > 0)
        fp = (mask_leaf_final > 0) & (mask_gt_leaf == 0)
        fn = (mask_leaf_final == 0) & (mask_gt_leaf > 0)
        vis_diff_daun[tp] = [0, 220, 0]     # Hijau (BGR) = Cocok (TP)
        vis_diff_daun[fp] = [255, 140, 0]   # Biru (BGR)  = Over-segmentasi (FP)
        vis_diff_daun[fn] = [0, 0, 255]     # Merah (BGR) = Under-segmentasi (FN)

        validasi_gt = {
            "kelas_gt": kelas_gt,
            "label_gt": LABEL_TAMPIL.get(kelas_gt, "Tidak Diketahui"),
            "cocok_kelas": (kelas == kelas_gt) if kelas_gt is not None else None,
            "vis_gt_resized": vis_gt_resized,
            "mask_gt_leaf": mask_gt_leaf,
            "mask_gt_gejala": mask_gt_gejala,
            "vis_diff_daun": vis_diff_daun,
            "iou_daun": iou_daun,
            "dice_daun": dice_daun,
            "iou_gejala": iou_gejala,
            "dice_gejala": dice_gejala,
            "rasio_gt": round(rasio_gt, 2)
        }

    return {
        # Output Utama
        "img_resized": img_resized,
        "mask_leaf": mask_leaf_final,
        "mask_gejala": mask_gejala_final,
        "overlay": blended,
        "vis_kontur": vis_kontur,

        # Tahap 1: CIELAB & Blur
        "lab_l_before": l_before,
        "lab_l_after": l_after,
        "img_clahe": img_clahe,
        "img_blur": img_blur,

        # Tahap 2: HSV
        "img_hsv": hsv,
        "channel_h": h,
        "vis_hue_spektrum": vis_hue_spektrum,
        "channel_s": s,
        "channel_v": v,

        # Tahap 3: Segmentasi Daun
        "mask_leaf_raw": mask_leaf_raw,
        "mask_leaf_close": mask_leaf_close,
        "mask_leaf_open": mask_leaf_open,

        # Tahap 4: Segmentasi Gejala
        "mask_hijau_sehat": mask_hijau_sehat,
        "mask_klorosis": mask_klorosis,
        "mask_nekrosis_cokelat": mask_cokelat,
        "mask_nekrosis_hitam": mask_hitam,
        "mask_nekrosis": mask_nekrosis,
        "mask_gejala_raw": mask_gejala_raw,
        "mask_gejala_open": mask_gejala_open,

        # Tahap 5: CCA Visual & Detail
        "vis_cca_gejala": vis_cca_gejala,
        "detail_region": detail_region,

        # Metrik & Klasifikasi
        "luas_daun_px": luas_daun,
        "luas_sehat_px": luas_sehat_px,
        "luas_gejala_px": luas_gejala,
        "luas_klorosis_px": luas_klorosis,
        "luas_nekrosis_px": luas_nekrosis,
        "rasio_kerusakan": rasio,
        "rasio_klorosis": rasio_klorosis,
        "rasio_nekrosis": rasio_nekrosis,
        "jumlah_bercak": jumlah_bercak,
        "total_bercak_raw": total_bercak_raw,
        "total_komponen_daun_raw": total_komponen_daun_raw,
        "mean_hsv_daun": {"H": round(mean_h, 2), "S": round(mean_s, 2), "V": round(mean_v, 2)},
        "kelas": kelas,
        "label": LABEL_TAMPIL[kelas],

        # Validasi Ground Truth Roboflow
        "validasi_gt": validasi_gt
    }


def kalibrasi_otomatis_dataset(
    folder_citra="Dataset_Final",
    folder_labeled="Dataset_primer_labeled",
    min_lesion_area=DEFAULT_MIN_AREA
):
    """
    Mencari pasangan ambang (t_ringan, t_berat) dengan Macro-F1 terbaik
    pada dataset primer yang memiliki label Ground Truth.
    """
    daftar = indeks_dataset_primer(folder_citra, folder_labeled)
    sampel = []
    for item in daftar:
        if item["kelas_gt"] is None:
            continue
        im = cv2.imread(item["path_citra"])
        if im is None:
            continue
        res = analisis_daun_mangga(im, min_lesion_area=min_lesion_area)
        sampel.append((res["rasio_kerusakan"], item["kelas_gt"]))

    if not sampel:
        return BEST_T_RINGAN, BEST_T_BERAT, 0.0

    kandidat_r = np.arange(0.5, 8.5, 0.25)
    kandidat_b = np.arange(4.0, 25.0, 0.5)
    kelas_list = ["sehat", "gejala_ringan", "sakit_berat"]

    best_f1 = -1.0
    best_pair = (BEST_T_RINGAN, BEST_T_BERAT)

    for tr in kandidat_r:
        for tb in kandidat_b:
            if tb <= tr + 1.0:
                continue
            f1_per_kelas = []
            for k in kelas_list:
                tp = fp = fn = 0
                for rasio, gt in sampel:
                    pred = "sehat" if rasio < tr else ("gejala_ringan" if rasio < tb else "sakit_berat")
                    if pred == k and gt == k:
                        tp += 1
                    elif pred == k and gt != k:
                        fp += 1
                    elif pred != k and gt == k:
                        fn += 1
                denom = 2 * tp + fp + fn
                f1_per_kelas.append((2.0 * tp / denom) if denom > 0 else 0.0)
            macro_f1 = float(np.mean(f1_per_kelas))
            if macro_f1 > best_f1:
                best_f1 = macro_f1
                best_pair = (round(float(tr), 4), round(float(tb), 4))

    return best_pair[0], best_pair[1], round(best_f1, 4)