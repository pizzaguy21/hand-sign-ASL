import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from paper.common import (CLASSES, DATA_ROOT, OUT_FULL, PEOPLE, SEED, hamming_min, hashes, load_canvas,
                          load_manifest, model_input, nearest_neighbor, out_dir, random_split, rgb32)

OUT = out_dir()
CACHE = out_dir("cache")
RING_FRAC = 0.08
ABSENT = [CLASSES.index("J"), CLASSES.index("Z")]
SESSION_GAP_S = 3600


def crop_box(a):
    H, W = a.shape[:2]
    mag = (a[..., 0] > 150) & (a[..., 1] < 120) & (a[..., 2] > 150)
    ys, xs = np.nonzero(mag)
    if len(xs) >= 20 and xs.max() - xs.min() >= 28 and ys.max() - ys.min() >= 28:
        return xs.min() + 4, ys.min() + 4, xs.max() - 4, ys.max() - 4
    return 0, 0, W - 1, H - 1


def ring_features(canvas):
    a = np.asarray(canvas).astype(np.int16)
    x0, y0, x1, y1 = crop_box(a)
    inner = a[y0:y1 + 1, x0:x1 + 1]
    h, w = inner.shape[:2]
    r = max(2, int(round(RING_FRAC * min(h, w))))
    ring = np.ones((h, w), bool)
    ring[r:h - r, r:w - r] = False
    px = inner[ring].reshape(-1, 3).astype(np.float64)
    skel = ((px[:, 0] > 245) & (px[:, 1] > 245) & (px[:, 2] > 245)) | ((px[:, 0] > 170) & (px[:, 1] < 90) & (px[:, 2] < 90))
    if (~skel).sum() > 20:
        px = px[~skel]
    return np.r_[px.mean(0), px.std(0)]


def geometry_features(canvas):
    a = np.asarray(canvas)
    x0, y0, x1, y1 = crop_box(a)
    w, h = (x1 - x0 + 1) / a.shape[1], (y1 - y0 + 1) / a.shape[0]
    return np.array([w, h, w / h])


def features(df):
    path = CACHE / "fitur_dasar_v2.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if list(z["relpath"]) == list(df["relpath"]):
            return z["X"], z["R"], z["G"]
    t0 = time.time()
    X = np.empty((len(df), 32 * 32 * 3), np.float32)
    R, G = np.empty((len(df), 6)), np.empty((len(df), 3))
    for i, rel in enumerate(df["relpath"]):
        c = load_canvas(DATA_ROOT / rel)
        X[i], R[i], G[i] = rgb32(c), ring_features(c), geometry_features(c)
        if i % 2000 == 0:
            print(f"  memuat {i}/{len(df)} ({time.time() - t0:.0f} dtk)", flush=True)
    np.savez(path, X=X, R=R, G=G, relpath=df["relpath"].to_numpy().astype(str))
    return X, R, G


def protocols(df, rsplit):
    split, source = df["split"].to_numpy(), df["source"].to_numpy()
    yield "0", "acak", rsplit == "train", rsplit == "test"
    yield "1", "waktu", split == "train", split == "test"
    for p in PEOPLE:
        yield "2", f"orang_baru_{p}", (split == "train") & (source != p), source == p


def logreg_acc(F, y, tr, te):
    sc = StandardScaler().fit(F[tr])
    clf = LogisticRegression(max_iter=3000).fit(sc.transform(F[tr]), y[tr])
    return clf.predict(sc.transform(F[te])) == y[te]


def main():
    df = load_manifest()
    rsplit = random_split(df, SEED)
    df.assign(split_random=rsplit)[["relpath", "source", "label", "split_random"]].to_csv(OUT / "split_random.csv", index=False)
    rsplit = rsplit.to_numpy()
    for s in ["train", "val", "test"]:
        a = df[rsplit == s].groupby(["source", "label"]).size()
        b = df[df["split"] == s].groupby(["source", "label"]).size()
        assert a.equals(b), f"jumlah {s} berbeda dari pembagian waktu"
    print("Pembagian acak:", pd.Series(rsplit).value_counts().to_dict(), "(sama dengan pembagian waktu per sumber dan huruf)")

    h = hashes(df["dhash_hex"])
    y = df["label_id"].to_numpy()
    src = df["source"].to_numpy()
    rel = df["relpath"].to_numpy()
    t = df["t_capture"].to_numpy()

    dh_rows, per_img = [], []
    for level, name, tr, te in protocols(df, rsplit):
        te_idx = np.nonzero(te)[0]
        d_same = np.full(len(te_idx), 65, np.int16)
        nn_rel = np.empty(len(te_idx), object)
        dt = np.full(len(te_idx), np.nan)
        for c in np.unique(y[te_idx]):
            sel = y[te_idx] == c
            tr_c = np.nonzero(tr & (y == c))[0]
            d, a = hamming_min(h[te_idx[sel]], h[tr_c])
            d_same[sel], nn_rel[sel] = d, rel[tr_c[a]]
            for s in np.unique(src[te_idx[sel]]):
                sel2 = sel & (src[te_idx] == s)
                tr_cs = np.nonzero(tr & (y == c) & (src == s))[0]
                if len(tr_cs):
                    dt[sel2] = np.abs(t[te_idx[sel2]][:, None] - t[tr_cs][None, :]).min(1)
        d_any, _ = hamming_min(h[te_idx], h[np.nonzero(tr)[0]])
        per_img.append(pd.DataFrame({"tingkat": level, "protokol": name, "relpath": rel[te_idx], "source": src[te_idx],
                                     "d_huruf_sama": d_same, "latih_terdekat": nn_rel, "d_semua": d_any,
                                     "detik_ke_frame_latih_terdekat": dt}))
        groups = [("semua", np.ones(len(te_idx), bool))]
        if level in ("0", "1"):
            groups += [(s, src[te_idx] == s) for s in ["kaggle"] + PEOPLE]
        for gname, g in groups:
            d = d_same[g]
            dh_rows.append({"tingkat": level, "protokol": name, "sumber_uji": gname, "n_uji": int(g.sum()),
                            "% d=0": 100 * float((d == 0).mean()), "% d<=3": 100 * float((d <= 3).mean()),
                            "% d<=6": 100 * float((d <= 6).mean()), "% d<=10": 100 * float((d <= 10).mean()),
                            "median d": float(np.median(d)), "% d<=6 (huruf apa saja)": 100 * float((d_any[g] <= 6).mean()),
                            "median detik ke frame latih": float(np.nanmedian(dt[g])) if np.isfinite(dt[g]).any() else np.nan})
    dh = pd.DataFrame(dh_rows).round(2)
    dh.to_csv(OUT / "ladder_dhash.csv", index=False)
    pi = pd.concat(per_img, ignore_index=True)
    pi.to_csv(OUT / "dhash_terdekat.csv", index=False)
    print("\n== Kembaran dHash dan jarak waktu ==")
    print(dh.to_string(index=False))

    print("\nMemuat gambar ...", flush=True)
    X, R, G = features(df)
    feats = {"warna_tepi": R, "geometri_crop": G, "gabungan": np.hstack([R, G])}
    in24 = ~np.isin(y, ABSENT)
    nn_rows, id_rows = [], []
    for level, name, tr, te in protocols(df, rsplit):
        hit = nearest_neighbor(X[tr], y[tr], X[te]) == y[te]
        te24, tr24 = te & in24, tr & in24
        hit24 = nearest_neighbor(X[tr24], y[tr24], X[te24]) == y[te24]
        hits_f = {k: logreg_acc(F, y, tr, te) for k, F in feats.items()}
        groups = [("semua", np.ones(te.sum(), bool))]
        if level in ("0", "1"):
            groups += [(s, src[te] == s) for s in ["kaggle"] + PEOPLE]
        src24 = src[te24]
        for gname, g in groups:
            g24 = np.ones(te24.sum(), bool) if gname == "semua" else src24 == gname
            nn_rows.append({"tingkat": level, "protokol": name, "sumber_uji": gname, "n_uji": int(g.sum()),
                            "akurasi_1nn_26": round(float(hit[g].mean()), 4),
                            "akurasi_1nn_24": round(float(hit24[g24].mean()), 4)})
            id_rows.append({"analisis": "model_gabungan", "tingkat": level, "protokol": name, "sumber_uji": gname,
                            "n_uji": int(g.sum()), **{k: round(float(v[g].mean()), 4) for k, v in hits_f.items()},
                            "tebakan_acak": round(1 / 26, 4)})

    split = df["split"].to_numpy()
    for s in ["kaggle"] + PEOPLE:
        for level, trm, tem in [("0", rsplit == "train", rsplit == "test"), ("1", split == "train", split == "test")]:
            tr, te = trm & (src == s), tem & (src == s)
            id_rows.append({"analisis": "model_per_sumber", "tingkat": level, "protokol": "acak" if level == "0" else "waktu",
                            "sumber_uji": s, "n_uji": int(te.sum()),
                            **{k: round(float(logreg_acc(F, y, tr, te).mean()), 4) for k, F in feats.items()},
                            "tebakan_acak": round(1 / 26, 4)})

    kg = df[df["source"] == "kaggle"]
    sess = pd.Series(0, index=kg.index)
    two = []
    for letter, g in kg.groupby("label"):
        g = g.sort_values("t_capture")
        gaps = np.diff(g["t_capture"].to_numpy())
        k = int(np.argmax(gaps)) + 1
        if gaps[k - 1] > SESSION_GAP_S:
            sess.loc[g.index[k:]] = 1
            two.append(letter)
    if len(two) >= 2:
        m = kg["label"].isin(two).to_numpy()
        idx = kg.index.to_numpy()[m]
        s_arr = sess.loc[idx].to_numpy()
        for a_, b_ in [(0, 1), (1, 0)]:
            tr = np.zeros(len(df), bool); te = np.zeros(len(df), bool)
            tr[idx[s_arr == a_]] = True; te[idx[s_arr == b_]] = True
            row = {"analisis": f"kaggle_lintas_sesi_{a_}ke{b_}", "tingkat": "-", "protokol": f"{len(two)} huruf: {''.join(two)}",
                   "sumber_uji": "kaggle", "n_uji": int(te.sum()), "tebakan_acak": round(1 / len(two), 4)}
            row.update({k: round(float(logreg_acc(F, y, tr, te).mean()), 4) for k, F in feats.items()})
            row["akurasi_1nn"] = round(float((nearest_neighbor(X[tr], y[tr], X[te]) == y[te]).mean()), 4)
            id_rows.append(row)

    nn = pd.DataFrame(nn_rows)
    nn.to_csv(OUT / "ladder_1nn.csv", index=False)
    idr = pd.DataFrame(id_rows)
    idr.to_csv(OUT / "identitas_rekaman.csv", index=False)
    old = OUT / "ladder_warna_latar.csv"
    if old.exists():
        old.unlink()
    print("\n== 1NN piksel 32x32 ==")
    print(nn.to_string(index=False))
    print("\n== Identitas rekaman (akurasi menebak huruf dari ciri sederhana) ==")
    print(idr.to_string(index=False))

    old_nn = pd.read_csv(OUT_FULL / "holdout_comparison.csv")
    row = old_nn[old_nn["Model"].str.contains("1NN")].iloc[0]
    print("\nAngka lama 1NN (holdout_comparison.csv):",
          {p: row[f"Akurasi {p}"] for p in PEOPLE}, "| sesi dikenal:", row["Akurasi sesi dikenal (per gambar)"])

    rng = np.random.RandomState(SEED)
    a0 = pi[(pi["tingkat"] == "0") & (pi["d_huruf_sama"] == 0)]
    a1 = pi[pi["tingkat"] == "1"]
    pk = pd.concat([a0.iloc[rng.choice(len(a0), min(30, len(a0)), replace=False)],
                    a1.iloc[rng.choice(len(a1), 20, replace=False)]], ignore_index=True)
    pk[["tingkat", "protokol", "source", "relpath", "latih_terdekat", "d_huruf_sama",
        "detik_ke_frame_latih_terdekat"]].to_csv(OUT / "contoh_kembaran.csv", index=False)
    T, cols = 112, 5
    sheet = Image.new("RGB", (cols * (2 * T + 14), int(np.ceil(len(pk) / cols)) * (T + 16)), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    for k, r in enumerate(pk.itertuples()):
        x, yy = (k % cols) * (2 * T + 14), (k // cols) * (T + 16)
        sheet.paste(model_input(load_canvas(DATA_ROOT / r.relpath)).resize((T, T)), (x, yy))
        sheet.paste(model_input(load_canvas(DATA_ROOT / r.latih_terdekat)).resize((T, T)), (x + T + 2, yy))
        dr.text((x + 2, yy + T + 2), f"#{k + 1} T{r.tingkat} d={r.d_huruf_sama} {r.source}", fill=(0, 0, 0))
    sheet.save(OUT / "contoh_kembaran.jpg", quality=90)
    print("\nDONE: ladder_audit ->", OUT)


if __name__ == "__main__":
    main()
