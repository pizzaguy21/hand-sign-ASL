import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from paper.common import MODELS, SEED, load_manifest, out_dir

OUT = out_dir()
PRED = OUT / "preds"
OVERRIDE_CHELA = {"C": "Left", "H": "Right", "M": "Right", "Q": "Right"}
N_BOOT = 2000


def load(person, model, suffix):
    z = np.load(PRED / f"orang_baru_{person}_{model}{suffix}.npz")
    y = z["y"]
    return z["relpath"], y, z["probs_asli"].astype(np.float32).argmax(1) == y, z["probs_cermin"].astype(np.float32).argmax(1) == y


def letter_groups(letters):
    return [np.nonzero(letters == u)[0] for u in np.unique(letters)]


def boot(stat, groups, rng):
    vals = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(stat(np.concatenate([groups[i] for i in pick])))
    return np.nanpercentile(vals, [2.5, 97.5])


def did(idx, hand, gain):
    l, r = idx[hand[idx] == "Left"], idx[hand[idx] == "Right"]
    return gain[l].mean() - gain[r].mean() if len(l) and len(r) else np.nan


def session_labels(fr):
    lab = {}
    for letter, g in fr.groupby("label"):
        g = g.sort_values("t_capture")
        if letter in OVERRIDE_CHELA:
            lab.update({r: OVERRIDE_CHELA[letter] for r in g["relpath"]})
            continue
        k = int(np.argmax(np.diff(g["t_capture"].to_numpy()))) + 1
        lab.update({r: ("Right" if i < k else "Left") for i, r in enumerate(g["relpath"])})
    return lab


def main(suffix=""):
    rng = np.random.default_rng(SEED)
    df = load_manifest().set_index("relpath")
    mp_hand = pd.read_csv(OUT / "label_tangan.csv").set_index("relpath")["hand"]
    chela_sess = session_labels(df[df["source"] == "chela"].reset_index())
    rows, per_letter = [], []
    for model in MODELS:
        data = {}
        for person in ["steven", "chela", "gea"]:
            rel, y, h0, h1 = load(person, model, suffix)
            letters = df.loc[rel, "label"].to_numpy()
            hand = mp_hand.reindex(rel).to_numpy().astype(object)
            data[person] = (rel, letters, hand, h0, h1)
            groups = letter_groups(letters)
            gain = h1.astype(float) - h0.astype(float)
            auto = np.where(hand == "Left", h1, h0)
            for what, val, ci in [
                ("akurasi_asli", h0.mean(), boot(lambda i: h0[i].mean(), groups, rng)),
                ("kenaikan_cermin_otomatis", (auto.astype(float) - h0).mean(),
                 boot(lambda i: (auto[i].astype(float) - h0[i]).mean(), groups, rng)),
                ("kenaikan_selalu_cermin", gain.mean(), boot(lambda i: gain[i].mean(), groups, rng))]:
                rows.append({"model": model, "orang": person, "label": "mediapipe", "ukuran": what,
                             "nilai": val, "ci_lo": ci[0], "ci_hi": ci[1], "n": len(y)})
            labelings = [("mediapipe", hand)]
            if person == "chela":
                labelings.append(("sesi", np.array([chela_sess[r] for r in rel], dtype=object)))
            for lname, hnd in labelings:
                for hname in ["Left", "Right"]:
                    m = hnd == hname
                    rows.append({"model": model, "orang": person, "label": lname, "ukuran": f"akurasi_asli_{hname}",
                                 "nilai": h0[m].mean() if m.any() else np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                                 "n": int(m.sum())})
                if (hnd == "Left").any() and (hnd == "Right").any():
                    allidx = np.arange(len(y))
                    ci = boot(lambda i: did(i, hnd, gain), groups, rng)
                    rows.append({"model": model, "orang": person, "label": lname, "ukuran": "DiD_cermin_kiri_minus_kanan",
                                 "nilai": did(allidx, hnd, gain), "ci_lo": ci[0], "ci_hi": ci[1], "n": len(y)})
                if person == "chela":
                    diffs = []
                    for u in np.unique(letters):
                        L, R = (letters == u) & (hnd == "Left"), (letters == u) & (hnd == "Right")
                        if L.sum() >= 3 and R.sum() >= 3:
                            diffs.append(h0[L].mean() - h0[R].mean())
                            per_letter.append({"model": model, "label": lname, "huruf": u, "n_kiri": int(L.sum()),
                                               "n_kanan": int(R.sum()), "akurasi_kiri": h0[L].mean(),
                                               "akurasi_kanan": h0[R].mean()})
                    rows.append({"model": model, "orang": person, "label": lname, "ukuran": "kiri_minus_kanan_per_huruf",
                                 "nilai": np.mean(diffs) if diffs else np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                                 "n": len(diffs)})
                    pooled = h0[hnd == "Left"].mean() - h0[hnd == "Right"].mean()
                    rows.append({"model": model, "orang": person, "label": lname, "ukuran": "kiri_minus_kanan_gabungan",
                                 "nilai": pooled, "ci_lo": np.nan, "ci_hi": np.nan, "n": len(y)})

        _, lg, _, g0, g1 = data["gea"]
        _, ls, hs, s0, s1 = data["steven"]
        gg, gs = g1.astype(float) - g0, (s1.astype(float) - s0)
        sr = hs == "Right"
        grp_g, grp_s = letter_groups(lg), letter_groups(np.where(sr, ls, "_"))
        grp_s = [g for g in grp_s if sr[g[0]]]
        vals = []
        for _ in range(N_BOOT):
            ig = np.concatenate([grp_g[i] for i in rng.integers(0, len(grp_g), len(grp_g))])
            is_ = np.concatenate([grp_s[i] for i in rng.integers(0, len(grp_s), len(grp_s))])
            vals.append(gg[ig].mean() - gs[is_].mean())
        lo, hi = np.percentile(vals, [2.5, 97.5])
        rows.append({"model": model, "orang": "gea_vs_steven", "label": "pemilik_foto", "ukuran": "DiD_lintas_orang",
                     "nilai": gg.mean() - gs[sr].mean(), "ci_lo": lo, "ci_hi": hi, "n": len(gg) + int(sr.sum())})

    res = pd.DataFrame(rows)
    for c in ["nilai", "ci_lo", "ci_hi"]:
        res[c] = (100 * res[c]).round(1)
    res.to_csv(OUT / f"tangan_analisis{suffix}.csv", index=False)
    pd.DataFrame(per_letter).round(3).to_csv(OUT / f"tangan_per_huruf_chela{suffix}.csv", index=False)
    key = res[res["ukuran"].isin(["DiD_cermin_kiri_minus_kanan", "DiD_lintas_orang", "kenaikan_cermin_otomatis",
                                  "kiri_minus_kanan_per_huruf", "kiri_minus_kanan_gabungan"])]
    print(key.to_string(index=False))
    print("DONE: handedness_analysis (nilai dalam poin persen)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
