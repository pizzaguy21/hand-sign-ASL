import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd

from paper.common import (DATA_ROOT, MODELS, OUT_FULL, PEOPLE, REPO, assert_disjoint, load_canvas, load_manifest,
                          load_model, model_input, out_dir, predict_probs)

OUT = out_dir()
PRED = out_dir("preds")


def clean(bgr):
    x = bgr.astype(int)
    b, g, r = x[..., 0], x[..., 1], x[..., 2]
    m = ((r > 150) & (g < 110) & (b < 110)) | ((r > 180) & (b > 180) & (g < 90)) | ((r > 235) & (g > 235) & (b > 235))
    m = cv2.dilate((m * 255).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(bgr, m, 5, cv2.INPAINT_TELEA)


def label_hands(df):
    path = OUT / "label_tangan.csv"
    if path.exists():
        return pd.read_csv(path)
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(REPO / "hand_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_hands=1,
        min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
    grp = df[df["source"] != "kaggle"]
    rows, lms = [], np.full((len(grp), 21, 3), np.nan, np.float32)
    t0 = time.time()
    for i, r in enumerate(grp.itertuples()):
        rgb = cv2.cvtColor(clean(cv2.imread(str(DATA_ROOT / r.relpath))), cv2.COLOR_BGR2RGB)
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if res.hand_landmarks:
            h = res.handedness[0][0]
            rows.append((r.relpath, r.source, r.label, h.category_name, round(h.score, 3)))
            lms[i] = [(p.x, p.y, p.z) for p in res.hand_landmarks[0]]
        else:
            rows.append((r.relpath, r.source, r.label, "tidak_terdeteksi", np.nan))
        if i % 500 == 0:
            print(f"  deteksi {i}/{len(grp)} ({time.time() - t0:.0f} dtk)", flush=True)
    out = pd.DataFrame(rows, columns=["relpath", "source", "label", "hand", "score"])
    out.to_csv(path, index=False)
    np.savez_compressed(OUT / "landmark_kelompok.npz", relpath=out["relpath"].to_numpy().astype(str), landmarks=lms)
    return out


def summarize(rows, setting, who, model, hand_arr, y, p0, p1):
    auto = np.where((hand_arr == "Left")[:, None], p1, p0)
    for hname, g in [("semua", np.ones(len(y), bool)), ("Right", hand_arr == "Right"),
                     ("Left", hand_arr == "Left"), ("tidak_terdeteksi", hand_arr == "tidak_terdeteksi")]:
        if g.sum() == 0:
            continue
        rows.append({"setting": setting, "orang/sumber": who, "model": model, "tangan": hname, "n": int(g.sum()),
                     "akurasi_asli": float((p0[g].argmax(1) == y[g]).mean()),
                     "akurasi_dicerminkan": float((p1[g].argmax(1) == y[g]).mean()),
                     "akurasi_cermin_otomatis": float((auto[g].argmax(1) == y[g]).mean())})


def main(seed=None):
    import torch
    df = load_manifest()
    labels = label_hands(df)
    hand_of = dict(zip(labels["relpath"], labels["hand"]))
    print("\nLabel tangan per orang:")
    print(pd.crosstab(labels["source"], labels["hand"]).to_string())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, checks = [], []
    suffix = "" if seed is None else f"_seed{seed}"

    for person in PEOPLE:
        fr = df[df["source"] == person]
        train_rel = df[(df["split"] == "train") & (df["source"] != person)]["relpath"]
        assert_disjoint(train_rel, fr["relpath"], f"orang baru {person}")
        imgs = [model_input(load_canvas(DATA_ROOT / r)) for r in fr["relpath"]]
        y = fr["label_id"].to_numpy()
        hand_arr = fr["relpath"].map(hand_of).to_numpy()
        base = (OUT_FULL / "holdout" / person if seed is None
                else OUT / "runs" / "orang_baru" / "flip0" / f"seed{seed}" / person)
        for name in MODELS:
            saved = np.load(base / f"test_pred_{name}.npz")
            assert (saved["y"] == y).all(), "urutan prediksi tersimpan tidak sama dengan manifes"
            model = load_model(name, base / "checkpoints" / f"{name}_best.pt", device)
            p0, p1 = predict_probs(model, imgs, device), predict_probs(model, imgs, device, flip=True)
            np.savez_compressed(PRED / f"orang_baru_{person}_{name}{suffix}.npz", relpath=fr["relpath"].to_numpy().astype(str),
                                y=y, probs_asli=p0.astype(np.float16), probs_cermin=p1.astype(np.float16))
            checks.append({"set": f"orang_baru_{person}", "model": name,
                           "beda_dengan_prediksi_tersimpan": int((p0.argmax(1) != saved["p"]).sum())})
            summarize(rows, "orang_baru", person, name, hand_arr, y, p0, p1)
            del model
            torch.cuda.empty_cache()
        print(f"  selesai orang baru: {person}", flush=True)

    if seed is not None:
        res = pd.DataFrame(rows)
        res.to_csv(OUT / f"tangan_hasil{suffix}.csv", index=False)
        print(pd.DataFrame(checks).to_string(index=False))
        print("DONE: handedness", suffix)
        return

    fr = df[df["split"] == "test"]
    assert_disjoint(df[df["split"] == "train"]["relpath"], fr["relpath"], "sesi dikenal")
    imgs = [model_input(load_canvas(DATA_ROOT / r)) for r in fr["relpath"]]
    y = fr["label_id"].to_numpy()
    src = fr["source"].to_numpy()
    hand_arr = np.array([hand_of.get(r, "Right_kaggle") for r in fr["relpath"]], dtype=object)
    for name in MODELS:
        saved = np.load(OUT_FULL / f"test_pred_{name}.npz")
        assert (saved["y"] == y).all()
        model = load_model(name, OUT_FULL / "checkpoints" / f"{name}_best.pt", device)
        p0, p1 = predict_probs(model, imgs, device), predict_probs(model, imgs, device, flip=True)
        np.savez_compressed(PRED / f"sesi_dikenal_{name}.npz", relpath=fr["relpath"].to_numpy().astype(str),
                            y=y, probs_asli=p0.astype(np.float16), probs_cermin=p1.astype(np.float16))
        checks.append({"set": "sesi_dikenal", "model": name,
                       "beda_dengan_prediksi_tersimpan": int((p0.argmax(1) != saved["p"]).sum())})
        for s in ["kaggle"] + PEOPLE:
            g = src == s
            summarize(rows, "sesi_dikenal", s, name, hand_arr[g], y[g], p0[g], p1[g])
        del model
        torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    for c in ["akurasi_asli", "akurasi_dicerminkan", "akurasi_cermin_otomatis"]:
        res[c] = res[c].round(4)
    res.to_csv(OUT / "tangan_hasil.csv", index=False)
    print("\nCek reproduksi (jumlah prediksi yang berbeda dari prediksi tersimpan):")
    print(pd.DataFrame(checks).to_string(index=False))
    print("\nOrang baru, per tangan:")
    print(res[res["setting"] == "orang_baru"].to_string(index=False))
    print("DONE: handedness")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
