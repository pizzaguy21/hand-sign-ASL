import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from paper.common import CLASSES, MODELS, OUT, OUT_FULL, PEOPLE, SEED, load_manifest

RUNS = OUT / "runs"
ABSENT = [CLASSES.index("J"), CLASSES.index("Z")]
TL = MODELS[1:]
N_BOOT = 2000
rng = np.random.default_rng(SEED)


def cluster_ci(hit, letters):
    groups = [np.nonzero(letters == u)[0] for u in np.unique(letters)]
    vals = [hit[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
            for _ in range(N_BOOT)]
    return np.percentile(vals, [2.5, 97.5])


def add(rows, model, level, who, seed, flip, y, p, letters):
    hit = p == y
    lo, hi = cluster_ci(hit, letters)
    m24 = ~np.isin(y, ABSENT)
    rows.append({"model": model, "tingkat": level, "sumber": who, "seed": seed, "flip": flip, "n": len(y),
                 "akurasi": hit.mean(), "ci_lo": lo, "ci_hi": hi, "akurasi_24_huruf": hit[m24].mean()})


def main():
    df = load_manifest()
    by_rel = df.set_index("relpath")
    rows = []
    for m in MODELS:

        f = RUNS / "acak" / "flip0" / "seed42" / "semua" / f"test_pred_{m}.npz"
        if f.exists():
            z = np.load(f)
            src = by_rel.loc[z["relpath"], "source"].to_numpy()
            let = by_rel.loc[z["relpath"], "label"].to_numpy()
            for s in ["kaggle"] + PEOPLE:
                g = src == s
                add(rows, m, 0, s, 42, 0, z["y"][g], z["p"][g], let[g])

        te = df[df["split"] == "test"]
        z = np.load(OUT_FULL / f"test_pred_{m}.npz")
        assert (z["y"] == te["label_id"].to_numpy()).all()
        for s in ["kaggle"] + PEOPLE:
            g = (te["source"] == s).to_numpy()
            add(rows, m, 1, s, 42, 0, z["y"][g], z["p"][g], te["label"].to_numpy()[g])

        for person in PEOPLE:
            fr = df[df["source"] == person]
            z = np.load(OUT_FULL / "holdout" / person / f"test_pred_{m}.npz")
            assert (z["y"] == fr["label_id"].to_numpy()).all()
            add(rows, m, 2, person, 42, 0, z["y"], z["p"], fr["label"].to_numpy())
            for flip in (0, 1):
                for seed in ((1, 2) if flip == 0 else (42, 1, 2)):
                    f = RUNS / "orang_baru" / f"flip{flip}" / f"seed{seed}" / person / f"test_pred_{m}.npz"
                    if f.exists():
                        z = np.load(f)
                        add(rows, m, 2, person, seed, flip, z["y"], z["p"], by_rel.loc[z["relpath"], "label"].to_numpy())
    per = pd.DataFrame(rows)

    base = per[per["flip"] == 0]
    summ = (base.groupby(["model", "tingkat", "sumber"])
            .agg(akurasi=("akurasi", "mean"), akurasi_24_huruf=("akurasi_24_huruf", "mean"), n_seed=("seed", "nunique"))
            .reset_index())
    people_mean = (summ[summ["sumber"].isin(PEOPLE)].groupby(["model", "tingkat"])
                   .agg(akurasi=("akurasi", "mean"), akurasi_24_huruf=("akurasi_24_huruf", "mean")).reset_index()
                   .assign(sumber="rata2_3_orang"))
    summ = pd.concat([summ, people_mean], ignore_index=True)
    t3 = OUT / "ladder_tingkat3_f04.csv"
    if t3.exists():
        l3 = pd.read_csv(t3)
        l3 = l3[(l3["orientasi"] == "asli") & (l3["kelas"] == 26) & l3["model"].isin(MODELS)]
        summ = pd.concat([summ, pd.DataFrame({
            "model": l3["model"], "tingkat": 3, "sumber": "asl_a_terdeteksi", "akurasi": l3["akurasi_terdeteksi"],
            "tingkat_deteksi": l3["tingkat_deteksi"], "akurasi_semua_gambar": l3["akurasi_semua"]})], ignore_index=True)

    rq1 = []
    for m in TL:
        for person in PEOPLE:
            a1 = summ[(summ["model"] == m) & (summ["tingkat"] == 1) & (summ["sumber"] == person)]["akurasi"].iloc[0]
            l2 = summ[(summ["model"] == m) & (summ["tingkat"] == 2) & (summ["sumber"] == person)]
            rq1.append({"model": m, "orang": person, "tingkat1": a1, "tingkat2": l2["akurasi"].iloc[0],
                        "n_seed_tingkat2": int(l2["n_seed"].iloc[0]), "penurunan": a1 - l2["akurasi"].iloc[0]})
    rq1 = pd.DataFrame(rq1)

    t2 = per[(per["tingkat"] == 2) & per["model"].isin(TL)]
    piv = t2.pivot_table(index=["model", "sumber", "seed"], columns="flip", values="akurasi")
    rq3 = []
    if 1 in piv.columns:
        pairs = piv.dropna()
        for seed, g in pairs.groupby(level="seed"):
            d = g[1] - g[0]
            rq3.append({"seed": seed, "n_pasangan": len(d), "rata2_flip_minus_tanpa": d.mean(), "sd": d.std(ddof=1)})
        sd_seed = piv[0].groupby(level=["model", "sumber"]).std(ddof=1).mean()
        rq3.append({"seed": "semua", "n_pasangan": len(pairs), "rata2_flip_minus_tanpa": (pairs[1] - pairs[0]).mean(),
                    "sd": (pairs[1] - pairs[0]).std(ddof=1), "sd_antar_seed_tanpa_flip": sd_seed})
    rq3 = pd.DataFrame(rq3)

    for name, t in [("tangga_per_sumber", per), ("tangga_ringkas", summ), ("rq1_kontras", rq1), ("rq3_flip", rq3)]:
        num = t.select_dtypes("number").columns
        t[num] = t[num].round(4)
        t.to_csv(OUT / f"{name}.csv", index=False)
    print(summ[summ["sumber"].isin(["kaggle", "rata2_3_orang", "asl_a_terdeteksi"])].to_string(index=False))
    print("\nRQ1 (rata-rata per model):")
    print(rq1.groupby("model")[["tingkat1", "tingkat2", "penurunan"]].mean().round(4).to_string())
    if len(rq3):
        print("\nRQ3:")
        print(rq3.to_string(index=False))
    print("DONE: ladder_table")


if __name__ == "__main__":
    main()
