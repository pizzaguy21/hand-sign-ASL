import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from capture_photos import BORDER_PX, SIZE, draw_border, draw_skeleton
from paper.common import CLASSES, REPO, SEED, dhash64, load_canvas, model_input, out_dir

TARGET_SIDE = 95
PER_GROUP = 100
OUT = out_dir()


def make_detector():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(REPO / "hand_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_hands=1,
        min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))

    def detect(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.hand_landmarks:
            return None
        h = res.handedness[0][0]
        return np.array([(p.x, p.y, p.z) for p in res.hand_landmarks[0]], np.float32), h.category_name, float(h.score)
    return detect


MIN_BOX_FRAC = 0.4


def plausible(lm, H, W, min_frac):
    side = max((lm[:, 0].max() - lm[:, 0].min()) * W, (lm[:, 1].max() - lm[:, 1].min()) * H)
    return side >= min_frac * max(H, W)


def try_detect(detect, bgr, min_frac=MIN_BOX_FRAC):
    H, W = bgr.shape[:2]
    r = detect(bgr)
    rejected = r is not None and not plausible(r[0], H, W, min_frac)
    if r is not None and not rejected:
        return r, "asli"
    pad = int(round(0.25 * max(H, W)))
    r = detect(cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE))
    if r is None:
        return None, "gagal_kecil" if rejected else "gagal"
    lm, hand, score = r
    lm = lm.copy()
    lm[:, 0] = (lm[:, 0] * (W + 2 * pad) - pad) / W
    lm[:, 1] = (lm[:, 1] * (H + 2 * pad) - pad) / H
    if not plausible(lm, H, W, min_frac):
        return None, "gagal_kecil"
    return (lm, hand, score), "tepi25"


def render(bgr, lm):
    H, W = bgr.shape[:2]
    px, py = lm[:, 0] * W, lm[:, 1] * H
    side = max(px.max() - px.min(), py.max() - py.min(), 1.0)
    win = int(round(SIZE * side / TARGET_SIDE))
    cx, cy = (px.max() + px.min()) / 2, (py.max() + py.min()) / 2
    pad = win + 2

    edge = np.concatenate([bgr[0], bgr[-1], bgr[:, 0], bgr[:, -1]])
    fill = tuple(int(v) for v in np.median(edge, axis=0))
    big = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=fill)
    x0, y0 = int(round(cx + pad - win / 2)), int(round(cy + pad - win / 2))
    crop = big[y0:y0 + win, x0:x0 + win]
    frame = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA if win > SIZE else cv2.INTER_LINEAR)
    fx, fy = (px + pad - x0) / win, (py + pad - y0) / win
    draw_skeleton(frame, list(zip(fx.tolist(), fy.tolist())))
    draw_border(frame, BORDER_PX)
    return frame


def main(src_root, dst_root, min_frac):
    tag = f"f{str(min_frac).replace('.', '')}"
    src_root, dst_root = Path(src_root), Path(dst_root)
    dst_root.mkdir(parents=True, exist_ok=False)
    groups = {}
    for f in sorted(src_root.glob("*/*/color_*.png")):
        groups.setdefault((f.parent.parent.name, f.parent.name), []).append(f)
    signers, letters = sorted({k[0] for k in groups}), sorted({k[1] for k in groups})
    print(f"{len(signers)} orang {signers}, {len(letters)} huruf, {sum(map(len, groups.values()))} gambar warna")
    assert len(signers) == 5 and len(letters) == 24 and "j" not in letters and "z" not in letters

    detect = make_detector()
    rng = np.random.RandomState(SEED)
    rows, lms = [], []
    t0 = time.time()
    for k, ((signer, letter), fs) in enumerate(sorted(groups.items())):
        for i in sorted(rng.choice(len(fs), min(PER_GROUP, len(fs)), replace=False)):
            f = fs[i]
            bgr = cv2.imread(str(f))
            res, attempt = try_detect(detect, bgr, min_frac)
            row = {"signer": signer, "label": letter.upper(), "label_id": CLASSES.index(letter.upper()),
                   "src": f.relative_to(src_root).as_posix(), "w": bgr.shape[1], "h": bgr.shape[0],
                   "detected": res is not None, "attempt": attempt, "hand": "", "score": np.nan,
                   "relpath": "", "dhash_hex": ""}
            lm = np.full((21, 3), np.nan, np.float32)
            if res is not None:
                lm, row["hand"], row["score"] = res
                rel = Path(letter.upper()) / f"foto_asla_{signer}_{letter}_{f.stem}.jpg"
                (dst_root / rel.parent).mkdir(exist_ok=True)
                cv2.imwrite(str(dst_root / rel), render(bgr, lm), [cv2.IMWRITE_JPEG_QUALITY, 95])
                with Image.open(dst_root / rel) as im:
                    row["dhash_hex"] = dhash64(im)
                row["relpath"] = rel.as_posix()
            rows.append(row)
            lms.append(lm)
        if k % 20 == 0:
            print(f"  kelompok {k + 1}/{len(groups)} ({time.time() - t0:.0f} dtk)", flush=True)

    man = pd.DataFrame(rows)
    man.to_csv(OUT / f"asl_a_manifest_{tag}.csv", index=False)
    np.savez_compressed(OUT / f"asl_a_landmark_{tag}.npz", src=man["src"].to_numpy().astype(str), landmarks=np.stack(lms))
    print("\nTingkat deteksi per orang:")
    print(man.groupby("signer")["detected"].agg(["mean", "sum", "count"]).round(3).to_string())
    print("\nPercobaan:", man["attempt"].value_counts().to_dict())
    print("Label tangan (yang terdeteksi):", man.loc[man["detected"], "hand"].value_counts().to_dict())
    low = man.groupby("label")["detected"].mean().sort_values().head(6).round(3)
    print("Huruf dengan deteksi terendah:", low.to_dict())

    ok = man[man["detected"]].sample(16, random_state=SEED)
    T = 120
    sheet = Image.new("RGB", (4 * (3 * T + 16), 4 * (T + 16)), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    for j, r in enumerate(ok.itertuples()):
        x, y = (j % 4) * (3 * T + 16), (j // 4) * (T + 16)
        sheet.paste(Image.open(src_root / r.src).convert("RGB").resize((T, T)), (x, y))
        sheet.paste(Image.open(dst_root / r.relpath).convert("RGB").resize((T, T)), (x + T + 2, y))
        sheet.paste(model_input(load_canvas(dst_root / r.relpath)).resize((T, T)), (x + 2 * T + 4, y))
        dr.text((x + 2, y + T + 2), f"{r.signer} {r.label} {r.hand}", fill=(0, 0, 0))
    sheet.save(OUT / f"asl_a_contoh_{tag}.jpg", quality=90)
    print("DONE: asl_a_prepare ->", OUT / f"asl_a_manifest_{tag}.csv")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else MIN_BOX_FRAC)
