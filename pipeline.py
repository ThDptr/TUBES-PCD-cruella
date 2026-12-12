"""
pipeline.py - Pipeline PCD klasik deteksi kondisi daun mangga (Kelompok Cruella)

Tahapan (sesuai laporan):
1. Pra-pemrosesan : resize, CLAHE pada kanal L (CIELAB) untuk isolasi daun, Gaussian Blur
2. Segmentasi HSV & CIELAB : mask daun vs kertas HVS putih, lalu piksel gejala
   (kuning/klorosis, cokelat/gelap/embun jelaga, bercak putih, & Top-Hat/Black-Hat)
3. Morphological filtering : closing + opening (kernel elips) & Zona Sebaran Morfologi
4. Region labeling : connected components 8-konektivitas (daun terbesar, filter tulang daun & bercak kecil)
5. Klasifikasi rule-based : Zona Sebaran Morfologi & Rasio Nekrosis -> sehat / gejala_ringan / sakit_berat
"""
import os
import time
from dataclasses import dataclass, asdict

import cv2
import numpy as np

KELAS_URUTAN = ["sehat", "gejala_ringan", "sakit_berat"]
LABEL_TAMPIL = {"sehat": "Sehat", "gejala_ringan": "Gejala Ringan", "sakit_berat": "Sakit Berat"}

# Batas default terkalibrasi pada Zona Sebaran Morfologi (%)
T_RINGAN_DEFAULT = 12.0
T_BERAT_DEFAULT = 28.0
T_NEKROSIS_BERAT = 8.0


@dataclass
class Opsi:
    """Seluruh opsi pipeline. Toggle dipakai untuk demo studi ablasi di aplikasi."""
    ruang_warna: str = "HSV"          # "HSV" (usulan) | "RGB" (baseline pembanding)
    mode_gejala: str = "adaptif"      # "adaptif" (relatif terhadap daun, bebas distorsi CLAHE) | "tetap" (notebook)
    gunakan_clahe: bool = True
    gunakan_morfologi: bool = True
    gunakan_region: bool = True
    min_area_lesi: int = 8            # piksel pada skala 512
    deteksi_putih: bool = True        # bintik putih/jamur tepung (adaptif terhadap S_p75 daun)
    t_ringan: float = T_RINGAN_DEFAULT
    t_berat: float = T_BERAT_DEFAULT
    sisi_kerja: int = 512             # sisi terpanjang saat resize

    def dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- util
def _elips(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def terapkan_clahe(img_bgr):
    """CLAHE pada kanal L (CIELAB) - meratakan pencahayaan tanpa mengubah hue."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _resize(img_bgr, sisi, ukuran_tetap=None):
    if ukuran_tetap is not None:
        return cv2.resize(img_bgr, ukuran_tetap, interpolation=cv2.INTER_AREA)
    h, w = img_bgr.shape[:2]
    skala = sisi / max(h, w)
    if abs(skala - 1.0) < 1e-3:
        return img_bgr.copy()
    interp = cv2.INTER_AREA if skala < 1 else cv2.INTER_CUBIC
    return cv2.resize(
        img_bgr,
        (max(1, int(round(w * skala))), max(1, int(round(h * skala)))),
        interpolation=interp,
    )


def _komponen_terbesar(mask):
    """Region labeling: pertahankan komponen terhubung terbesar lalu isi rongga interior."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    if n > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        out[lab == idx] = 255
        cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, 255, thickness=cv2.FILLED)
    return out, n - 1


def _peta_region(labels, regions):
    vis = np.zeros(labels.shape + (3,), np.uint8)
    n = len(regions)
    if n == 0:
        return vis
    h_img, w_img = labels.shape
    rng = np.random.default_rng(123)
    pal = rng.integers(80, 255, size=(n + 1, 3), dtype=np.uint8)
    for r in regions:
        rid = r["id"]
        vis[labels == rid] = pal[rid]
    for r in regions:
        rid = r["id"]
        x, y, w, h = r["x"], r["y"], r["lebar"], r["tinggi"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (220, 220, 220), 1)
        tx = min(max(x, 2), max(2, w_img - 32))
        ty = y - 4 if y >= 14 else min(h_img - 4, y + h + 12)
        cv2.putText(
            vis,
            f"#{rid}",
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return vis


# --------------------------------------------------------------------------- segmentasi daun
def _mask_daun(blur_bgr, opsi):
    if opsi.ruang_warna == "HSV":
        hsv = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2HSV)
        _, s, v = cv2.split(hsv)
        return (((s >= 38) | ((v < 65) & (s >= 15))).astype(np.uint8)) * 255
    b, g, r = cv2.split(blur_bgr)
    return ((~((r > 185) & (g > 185) & (b > 185))).astype(np.uint8)) * 255


# --------------------------------------------------------------------------- segmentasi gejala
def _gejala_hsv(blur_bgr, leaf_in, opsi):
    """
    Segmentasi gejala pada citra blur ringan (tanpa distorsi CLAHE pada mode adaptif),
    menggabungkan HSV, CIELAB Top-Hat a*, Black-Hat V, Excess Green, & filter bentuk CCA.
    """
    hsv = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    leaf_bool = leaf_in > 0

    if opsi.mode_gejala == "tetap":
        kuning = (h >= 14) & (h <= 31) & (s >= 50) & (v >= 70)
        cokelat = (h <= 20) & (s >= 45) & (v >= 25) & (v <= 160)
        gelap = v < 60
        putih = np.zeros_like(leaf_bool, dtype=bool)
        spot = np.zeros_like(leaf_bool, dtype=bool)
        ref = {"h_ref": None, "v_ref": None}
    else:
        lab = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2LAB)
        _, a_ch, _ = cv2.split(lab)
        b_bgr, g_bgr, r_bgr = cv2.split(blur_bgr.astype(np.int16))
        exg = 2 * g_bgr - r_bgr - b_bgr

        if leaf_bool.any():
            v_p75 = float(np.percentile(v[leaf_bool], 75))
            s_p75 = float(np.percentile(s[leaf_bool], 75))
            h_med = float(np.median(h[leaf_bool]))
        else:
            v_p75, s_p75, h_med = 60.0, 200.0, 36.0

        # 1. Klorosis kuning (menghindari hijau zaitun sehat dengan h_med & kanal a*)
        kuning = (
            (((h >= 19) & (h <= 20)) | ((h >= 21) & (h <= 26) & (h < h_med - 6.0)))
            & (s >= 60)
            & (v >= 65)
            & (a_ch >= 118)
        )
        # 2. Nekrosis cokelat / kering
        cokelat = ((h <= 18) | (h >= 165)) & (s >= 35) & (v >= 15) & (v <= 215)
        # 3. Embun jelaga / nekrosis hitam adaptif
        gelap = (
            (v < 14)
            | ((v < 38) & (s < 155) & (exg < 18))
            | ((v < min(42.0, 0.60 * v_p75)) & (s < min(145.0, 0.72 * s_p75)))
        )
        # 4. Bercak putih / embun tepung relatif terhadap saturasi daun
        if opsi.deteksi_putih:
            putih = (s < min(105.0, 0.48 * s_p75)) & (v > 65)
        else:
            putih = np.zeros_like(leaf_bool, dtype=bool)

        # 5. Bercak lokal kontras tinggi (Top-Hat a* & Black-Hat V), tersaring tulang daun
        tophat_a = cv2.morphologyEx(a_ch, cv2.MORPH_TOPHAT, _elips(21))
        blackhat_v = cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, _elips(15))
        spot_raw = (((tophat_a >= 7) & (a_ch >= 119)) | ((blackhat_v >= 25) & (v < 48))) & leaf_bool

        if opsi.gunakan_region:
            num_s, labels_s, stats_s, _ = cv2.connectedComponentsWithStats(
                spot_raw.astype(np.uint8) * 255, connectivity=8
            )
            spot = np.zeros_like(leaf_bool, dtype=bool)
            for cid in range(1, num_s):
                area_s = int(stats_s[cid, cv2.CC_STAT_AREA])
                w_s = int(stats_s[cid, cv2.CC_STAT_WIDTH])
                h_s = int(stats_s[cid, cv2.CC_STAT_HEIGHT])
                ar_s = max(w_s, h_s) / max(min(w_s, h_s), 1)
                ext_s = area_s / max(w_s * h_s, 1)
                if area_s >= 8 and not (ar_s > 3.5 and ext_s < 0.35):
                    spot[labels_s == cid] = True
        else:
            spot = spot_raw

        ref = {"h_ref": h_med, "v_ref": v_p75}

    kuning_m = (kuning & leaf_bool).astype(np.uint8) * 255
    nekrosis_m = ((cokelat | gelap | putih | spot) & leaf_bool).astype(np.uint8) * 255
    nekrosis_murni_m = ((cokelat | gelap) & leaf_bool).astype(np.uint8) * 255
    return kuning_m, nekrosis_m, nekrosis_murni_m, ref


def _gejala_rgb(blur_bgr, leaf_in):
    """Baseline: aturan RGB sederhana (tanpa HSV)."""
    b, g, r = [c.astype(np.int16) for c in cv2.split(blur_bgr)]
    leaf = leaf_in > 0
    kuning = ((r - g) > 8) & ((r - b) > 40) & leaf & (g > 90)
    nekrosis = (((r - g) > 15) & ~kuning | ((r < 75) & (g < 75) & (b < 75))) & leaf
    k_u8 = kuning.astype(np.uint8) * 255
    n_u8 = nekrosis.astype(np.uint8) * 255
    return k_u8, n_u8, n_u8, {"h_ref": None, "v_ref": None}


# --------------------------------------------------------------------------- pipeline utama
def analisis_daun(img_bgr, opsi: Opsi = None, ukuran_tetap=None):
    """Jalankan pipeline end-to-end pada satu citra BGR. Mengembalikan dict hasil + citra tiap tahap (RGB)."""
    opsi = opsi or Opsi()
    t0 = time.perf_counter()

    img = _resize(img_bgr, opsi.sisi_kerja, ukuran_tetap)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 1. Pra-pemrosesan untuk isolasi daun
    proc = terapkan_clahe(img) if opsi.gunakan_clahe else img.copy()
    blur_daun = cv2.GaussianBlur(proc, (5, 5), 0)

    # 2. Segmentasi daun
    daun_raw = _mask_daun(blur_daun, opsi)

    # 3. Morfologi pada mask daun
    if opsi.gunakan_morfologi:
        daun_m = cv2.morphologyEx(daun_raw, cv2.MORPH_CLOSE, _elips(7))
        daun_m = cv2.morphologyEx(daun_m, cv2.MORPH_OPEN, _elips(3))
    else:
        daun_m = daun_raw.copy()

    # 4. Region labeling daun (komponen terbesar = daun)
    if opsi.gunakan_region:
        daun, n_blob = _komponen_terbesar(daun_m)
    else:
        daun, n_blob = daun_m.copy(), int(cv2.connectedComponents(daun_m, connectivity=8)[0] - 1)

    interior = cv2.erode(daun, _elips(5)) if opsi.gunakan_morfologi else daun.copy()

    # 5. Segmentasi gejala di dalam daun (pada citra asli blur 3x3 jika mode adaptif)
    blur_gejala = cv2.GaussianBlur(img, (3, 3), 0) if opsi.mode_gejala == "adaptif" else blur_daun
    if opsi.ruang_warna == "HSV":
        kuning, nekrosis, nekrosis_murni, ref = _gejala_hsv(blur_gejala, interior, opsi)
    else:
        kuning, nekrosis, nekrosis_murni, ref = _gejala_rgb(blur_gejala, interior)

    gejala_raw = cv2.bitwise_or(kuning, nekrosis)
    gejala = gejala_raw.copy()
    if opsi.gunakan_morfologi:
        if opsi.mode_gejala == "adaptif":
            gejala = cv2.morphologyEx(gejala, cv2.MORPH_CLOSE, _elips(3))
        else:
            gejala = cv2.morphologyEx(gejala, cv2.MORPH_OPEN, _elips(3))
            gejala = cv2.morphologyEx(gejala, cv2.MORPH_CLOSE, _elips(5))

    # 6. Region labeling gejala + filter bercak kecil
    n, labels, stats, _ = cv2.connectedComponentsWithStats(gejala, connectivity=8)
    min_area = opsi.min_area_lesi if opsi.gunakan_region else 1
    gejala_final = np.zeros_like(gejala)
    labels_valid = np.zeros_like(labels)
    regions, rid = [], 0
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a >= min_area:
            rid += 1
            gejala_final[labels == i] = 255
            labels_valid[labels == i] = rid
            regions.append(
                {
                    "id": rid,
                    "luas_px": a,
                    "x": int(stats[i, cv2.CC_STAT_LEFT]),
                    "y": int(stats[i, cv2.CC_STAT_TOP]),
                    "lebar": int(stats[i, cv2.CC_STAT_WIDTH]),
                    "tinggi": int(stats[i, cv2.CC_STAT_HEIGHT]),
                }
            )

    luas_daun = int((daun > 0).sum())
    luas_int = max(int((interior > 0).sum()), 1)
    kuning_f = cv2.bitwise_and(kuning, gejala_final)
    nekro_f = cv2.bitwise_and(nekrosis, gejala_final)
    nekro_murni_f = cv2.bitwise_and(nekrosis_murni, gejala_final)

    pct = lambda m: (float((m > 0).sum()) / luas_int * 100.0) if luas_daun else 0.0
    rasio = pct(gejala_final)
    rasio_nek_murni = pct(nekro_murni_f)

    # Zona Sebaran Morfologi (Dilasi 15x15 di dalam interior daun)
    if opsi.gunakan_morfologi and opsi.ruang_warna == "HSV" and opsi.mode_gejala == "adaptif":
        mask_sebaran = cv2.bitwise_and(cv2.dilate(gejala_final, _elips(15)), interior)
        rasio_sebaran = pct(mask_sebaran)
    else:
        mask_sebaran = gejala_final.copy()
        rasio_sebaran = rasio

    for r in regions:
        r["persen_daun"] = round(r["luas_px"] / luas_int * 100.0, 3) if luas_daun else 0.0

    skor_klasifikasi = rasio_sebaran if (opsi.ruang_warna == "HSV" and opsi.mode_gejala == "adaptif" and opsi.gunakan_morfologi) else rasio
    if luas_daun == 0:
        kelas = "tidak_terdeteksi"
    else:
        kelas = klasifikasi(
            skor_klasifikasi,
            opsi.t_ringan,
            opsi.t_berat,
            rasio_nekrosis=rasio_nek_murni if (opsi.ruang_warna == "HSV" and opsi.mode_gejala == "adaptif") else 0.0,
        )

    # Visualisasi
    overlay = img_rgb.copy()
    overlay[kuning_f > 0] = (255, 215, 0)
    overlay[(nekro_f > 0) & (kuning_f == 0)] = (220, 38, 38)
    overlay = cv2.addWeighted(img_rgb, 0.45, overlay, 0.55, 0)
    cnts, _ = cv2.findContours(daun, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 230, 118), 2)

    return {
        "kelas": kelas,
        "label": LABEL_TAMPIL.get(kelas, "Daun tidak terdeteksi"),
        "rasio_gejala": rasio,
        "rasio_sebaran": rasio_sebaran,
        "rasio_kuning": pct(kuning_f),
        "rasio_nekrosis": rasio_nek_murni,
        "luas_daun_px": luas_daun,
        "luas_gejala_px": int((gejala_final > 0).sum()),
        "jumlah_region": len(regions),
        "regions": regions,
        "blob_awal": n_blob,
        "referensi": ref,
        "waktu_ms": (time.perf_counter() - t0) * 1000.0,
        "ukuran": img.shape[:2],
        "tahap": {
            "input": img_rgb,
            "praproses": cv2.cvtColor(blur_daun, cv2.COLOR_BGR2RGB),
            "mask_daun_mentah": daun_raw,
            "mask_daun_morfologi": daun_m,
            "mask_daun": daun,
            "mask_kuning": kuning_f,
            "mask_nekrosis": nekro_f,
            "mask_gejala_mentah": gejala_raw,
            "mask_gejala": gejala_final,
            "mask_sebaran": mask_sebaran,
            "peta_region": _peta_region(labels_valid, regions),
            "overlay": overlay,
        },
    }


def klasifikasi(rasio, t_ringan=T_RINGAN_DEFAULT, t_berat=T_BERAT_DEFAULT, rasio_nekrosis=0.0):
    if rasio_nekrosis >= T_NEKROSIS_BERAT:
        return "sakit_berat"
    if rasio < t_ringan:
        return "sehat"
    if rasio >= t_berat:
        return "sakit_berat"
    return "gejala_ringan"


# --------------------------------------------------------------------------- evaluasi dataset
COLOR_TO_CLASS = {(46, 204, 113): "sehat", (241, 196, 15): "gejala_ringan", (231, 76, 60): "sakit_berat"}


def baca_gt_mask(path, ukuran=(512, 512)):
    """Mask poligon Roboflow (latar RGB(18,18,18)) -> mask biner daun 0/255."""
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(f"Gagal membaca mask: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if (rgb.shape[1], rgb.shape[0]) != tuple(ukuran):
        rgb = cv2.resize(rgb, ukuran, interpolation=cv2.INTER_NEAREST)
    return (np.any(rgb != [18, 18, 18], axis=-1).astype(np.uint8)) * 255


def muat_dataset(img_dir, mask_root):
    """Pasangkan foto (Dataset_Final/daun_xxx.jpg) dengan mask berlabel ({kelas}/daun_xxx.png)."""
    rows, hilang = [], []
    for kelas in KELAS_URUTAN:
        d = os.path.join(mask_root, kelas)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith(".png"):
                continue
            stem = os.path.splitext(f)[0]
            img_path = next(
                (
                    os.path.join(img_dir, stem + e)
                    for e in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
                    if os.path.exists(os.path.join(img_dir, stem + e))
                ),
                None,
            )
            if img_path is None:
                hilang.append(stem)
                continue
            rows.append({"stem": stem, "img_path": img_path, "mask_path": os.path.join(d, f), "ground_truth": kelas})
    return rows, hilang


def iou_dice(pred, gt):
    p, g = pred > 0, gt > 0
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    den = p.sum() + g.sum()
    return (float(inter / union) if union else 0.0), (float(2 * inter / den) if den else 0.0)