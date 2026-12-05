import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import ImageOps
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from paper.common import (CLASSES, MODELS, OUT_FULL, SEED, assert_disjoint, hamming_min, hashes, load_canvas,
                          load_manifest, load_model, model_input, nearest_neighbor, out_dir, predict_probs, rgb32)
from paper.ladder_audit import ring_features

OUT = out_dir()
PRED = out_dir("preds")
ABSENT = [CLASSES.index("J"), CLASSES.index("Z")]
ORIENTS = ["asli", "cermin_otomatis", "selalu_cermin"]


def cluster_ci(hit, groups, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    fr = pd.DataFrame({"g": groups, "hit": hit}).groupby("g")["hit"].agg(["sum", "count"]).to_numpy()
    draws = rng.integers(0, len(fr), (n_boot, len(fr)))
    return np.percentile(fr[draws, 0].sum(1) / fr[draws, 1].sum(1), [2.5, 97.5])


def t_interval(vals):
    v = np.asarray(vals, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean() - h, v.mean() + h


def metrics(rows, name, man, det_mask, probs, orient, kinds=("26", "24")):
    y_all = man["label_id"].to_numpy()
    signer = man["signer"].to_numpy()
    for k in kinds:
        p = probs.copy()
        if k == "24":
            p[:, ABSENT] = -1
        pred = np.full(len(man), -1)
        pred[det_mask] = p.argmax(1)
        hit = pred == y_all
        by = pd.DataFrame({"signer": signer, "hit": hit, "det": det_mask})
        acc_s = by.groupby("signer")["hit"].mean()
        acc_det_s = by[by["det"]].groupby("signer")["hit"].mean()
        lo, hi = cluster_ci(hit, man["signer"] + "_" + man["label"])
        tlo, thi = t_interval(acc_s.to_numpy())
        rows.append({"model": name, "orientasi": orient, "kelas": k, "n": len(man),
                     "tingkat_deteksi": det_mask.mean(), "akurasi_semua": hit.mean(),
                     "ci_klaster_lo": lo, "ci_klaster_hi": hi, "akurasi_terdeteksi": hit[det_mask].mean(),
                     "macro_f1_semua": f1_score(y_all, pred, labels=sorted(set(y_all)), average="macro", zero_division=0),
                     "rata2_5_orang": acc_s.mean(), "t_lo": tlo, "t_hi": thi,
                     "rata2_orang_B_E": acc_s.drop("A").mean(),
                     "rata2_terdeteksi_B_E": acc_det_s.drop("A").mean(),
                     **{f"orang_{s}": v for s, v in acc_s.items()},
                     **{f"terdeteksi_{s}": v for s, v in acc_det_s.items()}})


def main(proc_root, tag, force_cpu=False):
    import torch
    proc_root = Path(proc_root)
    man = pd.read_csv(OUT / f"asl_a_manifest_{tag}.csv")
    det = man["detected"].to_numpy().astype(bool)
    md = man[det]
    left = (md["hand"] == "Left").to_numpy()
    print(f"[{tag}] {len(man)} gambar, terdeteksi {det.mean():.3f}; tangan kiri {left.mean():.3f} dari yang terdeteksi")
    print("Alasan:", man["attempt"].value_counts().to_dict())

    df = load_manifest()
    tr = (df["split"] == "train").to_numpy()
    assert_disjoint(df.loc[tr, "relpath"], md["relpath"], "tingkat 3")

    canv = [load_canvas(proc_root / r) for r in md["relpath"]]
    imgs = [model_input(c) for c in canv]
    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cpu":
        torch.set_num_threads(4)
    rows = []
    for name in MODELS:
        model = load_model(name, OUT_FULL / "checkpoints" / f"{name}_best.pt", device)
        p0 = predict_probs(model, imgs, device, batch=16)
        p1 = predict_probs(model, imgs, device, flip=True, batch=16)
        np.savez_compressed(PRED / f"asl_a_{tag}_{name}.npz", src=md["src"].to_numpy().astype(str),
                            y=md["label_id"].to_numpy(), hand=md["hand"].to_numpy().astype(str),
                            probs_asli=p0.astype(np.float16), probs_cermin=p1.astype(np.float16))
        for orient, pr in [("asli", p0), ("cermin_otomatis", np.where(left[:, None], p1, p0)), ("selalu_cermin", p1)]:
            metrics(rows, name, man, det, pr, orient)
        print(f"  selesai {name}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    z = np.load(OUT / "cache" / "fitur_dasar_v2.npz")
    assert list(z["relpath"]) == list(df["relpath"])
    X, R, y = z["X"], z["R"], df["label_id"].to_numpy()
    Xa = np.stack([rgb32(c) for c in canv])
    Xm = np.stack([rgb32(ImageOps.mirror(c)) for c in canv])
    oh = lambda q: np.eye(26)[q]
    tr24 = tr & ~np.isin(y, ABSENT)
    for orient, Xq in [("asli", Xa), ("cermin_otomatis", np.where(left[:, None], Xm, Xa)), ("selalu_cermin", Xm)]:
        metrics(rows, "1nn_32px", man, det, oh(nearest_neighbor(X[tr], y[tr], Xq)), orient, kinds=("26",))
        metrics(rows, "1nn_32px", man, det, oh(nearest_neighbor(X[tr24], y[tr24], Xq)), orient, kinds=("24",))
    Ra = np.stack([ring_features(c) for c in canv])
    sc = StandardScaler().fit(R[tr])
    clf = LogisticRegression(max_iter=3000).fit(sc.transform(R[tr]), y[tr])
    assert list(clf.classes_) == list(range(26))
    metrics(rows, "warna_tepi_crop", man, det, clf.predict_proba(sc.transform(Ra)), "asli")

    res = pd.DataFrame(rows)
    num = res.select_dtypes("number").columns
    res[num] = res[num].round(4)
    res.to_csv(OUT / f"ladder_tingkat3_{tag}.csv", index=False)

    h_tr, y_tr = hashes(df.loc[tr, "dhash_hex"]), y[tr]
    h_a, y_a = hashes(md["dhash_hex"]), md["label_id"].to_numpy()
    d = np.full(len(md), 65)
    for c in np.unique(y_a):
        d[y_a == c] = hamming_min(h_a[y_a == c], h_tr[y_tr == c])[0]
    md.assign(d_huruf_sama=d)[["signer", "label", "src", "relpath", "d_huruf_sama"]].to_csv(
        OUT / f"asl_a_dhash_{tag}.csv", index=False)
    print(f"\nKembaran dHash: % d<=6 = {100 * (d <= 6).mean():.2f}, % d=0 = {100 * (d == 0).mean():.2f}, median {np.median(d)}")
    show = res[(res["kelas"] == "26")][["model", "orientasi", "tingkat_deteksi", "akurasi_semua", "akurasi_terdeteksi",
                                        "rata2_5_orang", "t_lo", "t_hi", "rata2_orang_B_E"]]
    print(f"\nTingkat 3 [{tag}], 26 kelas:")
    print(show.to_string(index=False))
    print("DONE: asl_a_eval")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], force_cpu="--cpu" in sys.argv)
