import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import ImageOps
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from paper.common import (CLASSES, DATA_ROOT, OUT, OUT_FULL, PEOPLE, REPO, SEED, assert_disjoint, hamming_min, hashes,
                          load_canvas, load_manifest, model_input, nearest_neighbor, out_dir, random_split, rgb32)

CACHE = out_dir("cache")
PRED = out_dir("preds_fm")
ASLA_ROOT = REPO / "data-external" / "asl_a_f04"
ABSENT = [CLASSES.index("J"), CLASSES.index("Z")]
C_GRID = [0.01, 0.1, 1.0, 10.0]
MAX_ITER, TOL = 10000, 1e-8
TEMPLATES = ["a photo of the American Sign Language letter {}.", "a hand showing the letter {} in sign language.",
             "the fingerspelled letter {} in American Sign Language."]
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
NORMS = {"dino": IMAGENET, "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
         "resnet": IMAGENET}
PROBES = ["dino", "clip", "resnet"]
TL = ["mobilenet_v2", "mobilenet_v3_large", "resnet50", "efficientnet_b0"]
WARN_AT = 0.90
N_BOOT, N_PERM = 2000, 10000
rng = np.random.default_rng(SEED)


def hf_revision(repo_id):
    from huggingface_hub.constants import HF_HUB_CACHE
    ref = Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else "tidak_diketahui"


def load_models(device):
    import open_clip
    import timm
    import torch
    from torchvision import models as tvm
    dino = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    clip, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai", force_quick_gelu=True)
    assert any(type(m).__name__ == "QuickGELU" for m in clip.modules()), "CLIP OpenAI harus memakai QuickGELU"
    resnet = tvm.resnet50(weights="IMAGENET1K_V1")
    resnet.fc = torch.nn.Identity()
    fp = {"dino": "timm/vit_base_patch14_dinov2.lvd142m@224",
          "dino_revisi": hf_revision("timm/vit_base_patch14_dinov2.lvd142m"),
          "clip": "open_clip/ViT-B-16/openai/quick_gelu",
          "clip_revisi": hf_revision("timm/vit_base_patch16_clip_224.openai"),
          "resnet": "torchvision/resnet50/IMAGENET1K_V1", "norms": NORMS,
          "versi": [torch.__version__, timm.__version__, open_clip.__version__]}
    models = {"dino": dino.to(device).eval(), "clip": clip.to(device).eval(), "resnet": resnet.to(device).eval(),
              "tok": open_clip.get_tokenizer("ViT-B-16")}
    return models, fp


def extract(paths, models, device, mirror, batch=64):
    import torch
    from torchvision import transforms as T
    tfs = {k: T.Compose([T.ToTensor(), T.Normalize(*NORMS[k])]) for k in PROBES}
    out = {k: [] for k in PROBES + ["rgb"]}
    for s in range(0, len(paths), batch):
        canv = [load_canvas(p) for p in paths[s:s + batch]]
        if mirror:
            canv = [ImageOps.mirror(c) for c in canv]
        imgs = [model_input(c) for c in canv]
        out["rgb"].append(np.stack([rgb32(c) for c in canv]))
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            for k in PROBES:
                x = torch.stack([tfs[k](im) for im in imgs]).to(device)
                f = models[k].encode_image(x) if k == "clip" else models[k](x)
                out[k].append(f.float().cpu().numpy())
        if s % 4096 == 0:
            print(f"  fitur {s}/{len(paths)}", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


def features(name, paths, models, fp, device, mirror=False):
    path = CACHE / f"fm_{name}.npz"
    keys = np.array([str(p) for p in paths])
    sig = json.dumps({**fp, "mirror": mirror}, sort_keys=True)
    if path.exists():
        z = np.load(path)
        if "sidik_jari" in z.files and str(z["sidik_jari"]) == sig and np.array_equal(z["paths"], keys):
            return {k: z[k] for k in PROBES + ["rgb"]}
        print(f"  cache {path.name} tidak cocok dengan konfigurasi, diekstrak ulang", flush=True)
    f = extract(list(paths), models, device, mirror)
    np.savez(path, paths=keys, sidik_jari=np.array(sig), **f)
    return f


def l2(F):
    return F / np.linalg.norm(F, axis=1, keepdims=True)


def fit_probe(Ftr, ytr, Fva, yva, srcva):
    sc = StandardScaler().fit(l2(Ftr))
    Xtr, Xva = sc.transform(l2(Ftr)), sc.transform(l2(Fva))
    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=MAX_ITER, tol=TOL).fit(Xtr, ytr)
        hit = clf.predict(Xva) == yva
        acc = float(np.mean([hit[srcva == s].mean() for s in np.unique(srcva)]))
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    acc, C, clf = best
    n_iter = int(np.max(clf.n_iter_))
    if n_iter >= MAX_ITER:
        print(f"WARN: regresi logistik belum konvergen (C={C})", flush=True)

    def predict(F):
        full = np.zeros((len(F), 26), np.float32)
        full[:, clf.classes_] = clf.predict_proba(sc.transform(l2(F)))
        return full.argmax(1), full
    return predict, {"C": C, "val": acc, "n_iter": n_iter, "konvergen": n_iter < MAX_ITER, "n_latih": len(ytr)}


def zeroshot_weights(models, device):
    import torch
    W = []
    with torch.no_grad():
        for c in CLASSES:
            e = models["clip"].encode_text(models["tok"]([t.format(c) for t in TEMPLATES]).to(device)).float()
            e = e / e.norm(dim=-1, keepdim=True)
            m = e.mean(0)
            W.append((m / m.norm()).cpu().numpy())
    return np.stack(W)


def cluster_ci(hit, groups):
    uniq = np.unique(groups)
    if len(uniq) < 2:
        return np.nan, np.nan
    idx = [np.nonzero(groups == u)[0] for u in uniq]
    vals = [hit[np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])].mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def t_interval(vals):
    v = np.asarray(vals, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean() - h), float(v.mean() + h)


def record(rows, base, rel, y, pred, groups, letters, score=None, warn=False):
    tag = f"{base['metode']}__{base['protokol']}"
    np.savez_compressed(PRED / f"{tag}.npz", relpath=np.asarray(rel).astype(str), y=y, pred=pred,
                        score=(score.astype(np.float16) if score is not None else np.zeros(0, np.float16)))
    for g, m in groups.items():
        hit = pred[m] == y[m]
        m24 = ~np.isin(y[m], ABSENT)
        lo, hi = cluster_ci(hit, letters[m])
        acc = float(hit.mean())
        rows.append({**base, "sumber": g, "n": int(m.sum()), "akurasi": acc, "ci_lo": lo, "ci_hi": hi,
                     "akurasi_24_huruf": float(hit[m24].mean()) if m24.any() else np.nan})
        if warn and acc > WARN_AT:
            print(f"WARN: SKOR MENCURIGAKAN {tag} {g} {acc:.4f}", flush=True)


def block_split(frame, order_col, ratios=(0.70, 0.15, 0.15), buffer_frac=0.02):
    out = pd.Series("", index=frame.index, dtype=object)
    for _, g in frame.groupby(["signer", "label"]):
        idx = g.sort_values(order_col).index.to_numpy()
        b = max(1, int(round(buffer_frac * len(idx))))
        usable = len(idx) - 2 * b
        n_tr = int(round(ratios[0] * usable))
        n_va = max(1, int(round(ratios[1] * usable)))
        out.loc[idx] = (["train"] * n_tr + ["buffer"] * b + ["val"] * n_va + ["buffer"] * b
                        + ["test"] * (usable - n_tr - n_va))
    return out


def random_like(frame, base_split, seed=SEED):
    out = pd.Series("buffer", index=frame.index, dtype=object)
    r = np.random.RandomState(seed)
    for _, g in frame.groupby(["signer", "label"]):
        used = g.index[(base_split.loc[g.index] != "buffer").to_numpy()].to_numpy().copy()
        n_tr, n_va = int((base_split.loc[used] == "train").sum()), int((base_split.loc[used] == "val").sum())
        r.shuffle(used)
        out.loc[used] = ["train"] * n_tr + ["val"] * n_va + ["test"] * (len(used) - n_tr - n_va)
    return out


def first_half_mask(df, persons):
    m = np.zeros(len(df), bool)
    tr = df[(df["split"] == "train") & df["source"].isin(persons)]
    for _, g in tr.groupby(["source", "label"]):
        idx = g.sort_values("t_capture").index.to_numpy()
        m[idx[:int(round(len(idx) / 2))]] = True
    return m


def near_dup_pct(h, y, tr, te):
    d = np.full(te.sum(), 65)
    te_idx = np.nonzero(te)[0]
    for c in np.unique(y[te]):
        sel = y[te_idx] == c
        trc = np.nonzero(tr & (y == c))[0]
        if len(trc):
            d[sel] = hamming_min(h[te_idx[sel]], h[trc])[0]
    return float(100 * (d <= 6).mean()), float(np.median(d))


def e4_analysis():
    rows = []
    for f in glob.glob(str(OUT_FULL / "holdout" / "*" / "result_*.json")):
        r = json.loads(Path(f).read_text())
        if r["name"] in TL:
            rows.append({"model": r["name"], "orang": Path(f).parent.name, "flip": False, "seed": 42,
                         "val_ckpt_val_loss_terendah": r["best_val_acc"], "uji": r["test_acc"],
                         "berkas": Path(f).relative_to(REPO).as_posix()})
    for f in glob.glob(str(OUT / "runs" / "orang_baru" / "*" / "*" / "*" / "result_*.json")):
        r = json.loads(Path(f).read_text())
        if r["name"] in TL and not (r["seed"] == 42 and r["flip"] is False):
            rows.append({"model": r["name"], "orang": r["orang"], "flip": r["flip"], "seed": r["seed"],
                         "val_ckpt_val_loss_terendah": r["best_val_acc"], "uji": r["test_acc"],
                         "berkas": Path(f).relative_to(REPO).as_posix()})
    e = pd.DataFrame(rows)
    keys = ["orang", "flip"]
    e["val_terpusat"] = e["val_ckpt_val_loss_terendah"] - e.groupby(keys)["val_ckpt_val_loss_terendah"].transform("mean")
    e["uji_terpusat"] = e["uji"] - e.groupby(keys)["uji"].transform("mean")
    rho_obs = stats.spearmanr(e["val_terpusat"], e["uji_terpusat"])[0]
    groups = [g.index.to_numpy() for _, g in e.groupby(keys)]
    v = e["val_terpusat"].to_numpy()
    perm = np.empty(N_PERM)
    for i in range(N_PERM):
        vp = v.copy()
        for g in groups:
            vp[g] = v[rng.permutation(g)]
        perm[i] = stats.spearmanr(vp, e["uji_terpusat"])[0]
    summ = [{"analisis": "utama: di dalam (orang, flip), uji permutasi", "rho": rho_obs, "n_run": len(e),
             "p": float((np.sum(np.abs(perm) >= abs(rho_obs)) + 1) / (N_PERM + 1))}]
    for p, g in e.groupby("orang"):
        r_, p_ = stats.spearmanr(g["val_ckpt_val_loss_terendah"], g["uji"])
        summ.append({"analisis": f"per orang: {p}", "rho": r_, "n_run": len(g), "p": p_})
    r_, p_ = stats.spearmanr(e["val_ckpt_val_loss_terendah"], e["uji"])
    summ.append({"analisis": "sekunder: gabungan tanpa klaster (p terlalu kecil)", "rho": r_, "n_run": len(e), "p": p_})
    return e, pd.DataFrame(summ)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitur-saja", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_manifest()
    man = pd.read_csv(OUT / "asl_a_manifest_f04.csv")
    md = man[man["detected"]].reset_index(drop=True)
    models, fp = load_models(device)
    FM = features("manifest", [DATA_ROOT / r for r in df["relpath"]], models, fp, device)
    FA = features("asla_f04", [ASLA_ROOT / r for r in md["relpath"]], models, fp, device)
    FAm = features("asla_f04_cermin", [ASLA_ROOT / r for r in md["relpath"]], models, fp, device, mirror=True)
    W = zeroshot_weights(models, device)
    np.save(CACHE / "fm_clip_zeroshot_weights.npy", W)
    (OUT / "fm_konfigurasi.json").write_text(json.dumps(fp, indent=1), encoding="utf-8")
    print("Fitur:", {k: v.shape for k, v in FM.items()}, "| ASL-A:", FA["dino"].shape)
    print("Konfigurasi:", json.dumps(fp))
    if args.fitur_saja:
        print("DONE: fitur saja (belum ada akurasi uji)")
        return

    y, src, rel = df["label_id"].to_numpy(), df["source"].to_numpy(), df["relpath"].to_numpy()
    letters = df["label"].to_numpy()
    split, rs = df["split"].to_numpy(), random_split(df, SEED).to_numpy()
    rows, infos, zs_hist, store, fitted = [], [], [], {}, {}

    def zs_scores(F):
        return l2(F) @ W.T

    def protocol(level, name, tr, va, te, groups, warn):
        assert_disjoint(rel[tr], rel[te], f"{name} latih-uji")
        assert_disjoint(rel[va], rel[te], f"{name} val-uji")
        g_te = {g: m[te] for g, m in groups.items()}
        base = {"tingkat": level, "protokol": name}
        for k in PROBES:
            fn, info = fit_probe(FM[k][tr], y[tr], FM[k][va], y[va], src[va])
            fitted[(k, name)] = fn
            infos.append({"metode": f"{k}_probe", "protokol": name, **info})
            p, sc = fn(FM[k][te])
            store[(f"{k}_probe", name)] = p
            record(rows, {"metode": f"{k}_probe", **base}, rel[te], y[te], p, g_te, letters[te], sc, warn)
        s = zs_scores(FM["clip"][te])
        p = s.argmax(1)
        record(rows, {"metode": "clip_zeroshot", **base}, rel[te], y[te], p, g_te, letters[te], s, warn)
        zs_hist.extend({"protokol": name, "huruf": CLASSES[i], "jumlah_prediksi": int(c)}
                       for i, c in enumerate(np.bincount(p, minlength=26)))
        p = nearest_neighbor(FM["rgb"][tr], y[tr], FM["rgb"][te])
        store[("1nn_32px", name)] = p
        record(rows, {"metode": "1nn_32px", **base}, rel[te], y[te], p, g_te, letters[te], None, warn)

    per_src = {s: src == s for s in ["kaggle"] + PEOPLE}
    protocol(0, "acak", rs == "train", rs == "val", rs == "test", per_src, False)
    protocol(1, "waktu", split == "train", split == "val", split == "test", per_src, False)
    for p in PEOPLE:
        protocol(2, f"orang_baru_{p}", (split == "train") & (src != p), (split == "val") & (src != p), src == p,
                 {p: src == p}, True)
    e1 = pd.DataFrame(rows)
    e1["catatan"] = np.where((e1["tingkat"] == 1) & (e1["sumber"] == "chela"),
                             "uji tingkat 1 Chela = sesi rekam kedua dengan tangan lain", "")

    l1 = pd.read_csv(OUT / "ladder_1nn.csv")
    for p in PEOPLE:
        old = l1[l1["protokol"] == f"orang_baru_{p}"]["akurasi_1nn_26"].iloc[0]
        new = e1[(e1["metode"] == "1nn_32px") & (e1["protokol"] == f"orang_baru_{p}")]["akurasi"].iloc[0]
        assert abs(round(new, 4) - old) < 1e-4, f"1NN tingkat 2 {p} tidak sama dengan ladder_1nn.csv"

    yall, det = man["label_id"].to_numpy(), man["detected"].to_numpy().astype(bool)
    signer, lab_all = man["signer"].to_numpy(), man["label"].to_numpy()
    left = (md["hand"] == "Left").to_numpy()
    tr1 = split == "train"
    assert_disjoint(rel[tr1], md["relpath"], "tingkat 3")
    lvl3 = {"clip_zeroshot": (zs_scores(FA["clip"]), zs_scores(FAm["clip"])),
            "1nn_32px": (np.eye(26)[nearest_neighbor(FM["rgb"][tr1], y[tr1], FA["rgb"])],
                         np.eye(26)[nearest_neighbor(FM["rgb"][tr1], y[tr1], FAm["rgb"])])}
    for k in PROBES:
        lvl3[f"{k}_probe"] = (fitted[(k, "waktu")](FA[k])[1], fitted[(k, "waktu")](FAm[k])[1])
    t3 = []
    for meth, (s0, s1) in lvl3.items():
        for orient, sc in (("asli", s0), ("cermin_otomatis", np.where(left[:, None], s1, s0))):
            pa = sc.argmax(1)
            np.savez_compressed(PRED / f"{meth}__tingkat3_{orient}.npz", src=md["src"].to_numpy().astype(str),
                                y=md["label_id"].to_numpy(), pred=pa, score=sc.astype(np.float16))
            full = np.full(len(man), -1)
            full[det] = pa
            hit = full == yall
            per_s = pd.Series(hit).groupby(signer).mean()
            per_det = pd.Series(hit[det]).groupby(signer[det]).mean()
            lo, hi = cluster_ci(hit, np.char.add(signer.astype(str), lab_all.astype(str)))
            tlo, thi = t_interval(per_s.to_numpy())
            t3.append({"metode": meth, "orientasi": orient, "tingkat_deteksi": det.mean(),
                       "akurasi_terdeteksi": hit[det].mean(), "akurasi_semua": hit.mean(), "ci_klaster_lo": lo,
                       "ci_klaster_hi": hi, "rata2_5_orang": per_s.mean(), "t_lo": tlo, "t_hi": thi,
                       "rata2_orang_B_E": per_s.drop("A").mean(), "rata2_terdeteksi_B_E": per_det.drop("A").mean()})
            if hit[det].mean() > WARN_AT:
                print(f"WARN: SKOR MENCURIGAKAN {meth} tingkat 3 {orient} {hit[det].mean():.4f}", flush=True)
    t3 = pd.DataFrame(t3)
    old3 = pd.read_csv(OUT / "ladder_tingkat3_f04.csv")
    old3 = old3[(old3["model"] == "1nn_32px") & (old3["orientasi"] == "asli") & (old3["kelas"] == 26)]
    new3 = t3[(t3["metode"] == "1nn_32px") & (t3["orientasi"] == "asli")]["akurasi_terdeteksi"].iloc[0]
    assert abs(round(new3, 4) - old3["akurasi_terdeteksi"].iloc[0]) < 1e-4, "1NN tingkat 3 tidak sama dengan asl_a_eval"
    zs_l3 = lvl3["clip_zeroshot"][0].argmax(1)
    zs_hist.extend({"protokol": "tingkat3_asli", "huruf": CLASSES[i], "jumlah_prediksi": int(c)}
                   for i, c in enumerate(np.bincount(zs_l3, minlength=26)))

    md = md.assign(frame=md["src"].str.extract(r"_(\d+)\.png$")[0].astype(int))
    a_time = block_split(md, "frame")
    a_rand = random_like(md, a_time)
    a_time, a_rand = a_time.to_numpy(), a_rand.to_numpy()
    ya, sg, rel_a, la = md["label_id"].to_numpy(), md["signer"].to_numpy(), md["relpath"].to_numpy(), md["label"].to_numpy()
    ha = hashes(md["dhash_hex"])
    e2_rows, e2_dup = [], []

    def asla_protocol(name, tr, va, te, warn):
        assert_disjoint(rel_a[tr], rel_a[te], f"ASL-A {name} latih-uji")
        assert_disjoint(rel_a[va], rel_a[te], f"ASL-A {name} val-uji")
        pct, med = near_dup_pct(ha, ya, tr, te)
        e2_dup.append({"protokol": name, "n_latih": int(tr.sum()), "n_uji": int(te.sum()),
                       "% kembaran dHash<=6": pct, "median d": med})
        base = {"tingkat": "E2", "protokol": f"asla_{name}"}
        grp = {"semua": np.ones(te.sum(), bool)}
        for k in PROBES:
            fn, info = fit_probe(FA[k][tr], ya[tr], FA[k][va], ya[va], sg[va])
            infos.append({"metode": f"{k}_probe", "protokol": f"asla_{name}", **info})
            p, sc = fn(FA[k][te])
            record(e2_rows, {"metode": f"{k}_probe", **base}, rel_a[te], ya[te], p, grp, la[te], sc, warn)
        p = nearest_neighbor(FA["rgb"][tr], ya[tr], FA["rgb"][te])
        record(e2_rows, {"metode": "1nn_32px", **base}, rel_a[te], ya[te], p, grp, la[te], None, warn)

    asla_protocol("acak", a_rand == "train", a_rand == "val", a_rand == "test", False)
    asla_protocol("waktu", a_time == "train", a_time == "val", a_time == "test", False)
    for s in sorted(set(sg)):
        asla_protocol(f"orang_baru_{s}", (a_time == "train") & (sg != s), (a_time == "val") & (sg != s), sg == s, True)
    e2 = pd.DataFrame(e2_rows)
    e2["tebakan_acak"] = round(1 / 24, 4)

    e3_rows = []
    for p in PEOPLE:
        others = [q for q in PEOPLE if q != p]
        te = src == p
        half = first_half_mask(df, others)
        configs = [("0_kaggle_saja", "-", split == "train", ["kaggle"])]
        configs += [("1_kaggle+1_orang", q, (split == "train") & np.isin(src, ["kaggle", q]), ["kaggle", q]) for q in others]
        configs += [("2_kaggle+2_orang", "+".join(others), (split == "train") & (src != p), ["kaggle"] + others),
                    ("2b_kaggle+2_orang_separuh", "+".join(others), ((split == "train") & (src == "kaggle")) | half,
                     ["kaggle"] + others)]
        for cname, extra, tr, va_src in configs:
            if cname == "0_kaggle_saja":
                tr = tr & (src == "kaggle")
            va = (split == "val") & np.isin(src, va_src)
            assert_disjoint(rel[tr], rel[te], f"E3 {p} {cname}")
            assert_disjoint(rel[va], rel[te], f"E3 {p} {cname} val")
            base = {"tingkat": "E3", "protokol": f"E3_{p}_{cname}_{extra}", "orang_uji": p, "data_latih": cname,
                    "orang_tambahan": extra, "n_latih": int(tr.sum()), "n_latih_foto_kelompok": int((tr & (src != "kaggle")).sum())}
            g_te = {p: np.ones(te.sum(), bool)}
            for k in PROBES:
                fn, info = fit_probe(FM[k][tr], y[tr], FM[k][va], y[va], src[va])
                infos.append({"metode": f"{k}_probe", "protokol": base["protokol"], **info})
                pr, sc = fn(FM[k][te])
                if cname == "2_kaggle+2_orang":
                    assert np.array_equal(pr, store[(f"{k}_probe", f"orang_baru_{p}")]), "E3 (iii) harus sama dengan tingkat 2"
                record(e3_rows, {"metode": f"{k}_probe", **base}, rel[te], y[te], pr, g_te, letters[te], sc, True)
            pr = nearest_neighbor(FM["rgb"][tr], y[tr], FM["rgb"][te])
            if cname == "2_kaggle+2_orang":
                assert np.array_equal(pr, store[("1nn_32px", f"orang_baru_{p}")]), "E3 (iii) 1NN harus sama dengan tingkat 2"
            record(e3_rows, {"metode": "1nn_32px", **base}, rel[te], y[te], pr, g_te, letters[te], None, True)
    e3 = pd.DataFrame(e3_rows)

    e4, e4s = e4_analysis()

    ft = pd.read_csv(OUT / "tangga_per_sumber.csv")
    kontras = []
    for p in PEOPLE:
        a1 = ft[(ft["tingkat"] == 1) & (ft["sumber"] == p) & ft["model"].isin(TL)].groupby("model")["akurasi"].mean()
        a2 = ft[(ft["tingkat"] == 2) & (ft["sumber"] == p) & (ft["flip"] == 0) & ft["model"].isin(TL)].groupby("model")["akurasi"].mean()
        kontras.append({"eksperimen": "E1 tingkat 1->2", "metode": "cnn_tl_finetune_rata2", "kelompok": p,
                        "awal": a1.mean(), "akhir": a2.mean(), "selisih": a2.mean() - a1.mean()})
        for meth in [f"{k}_probe" for k in PROBES] + ["clip_zeroshot", "1nn_32px"]:
            v1 = e1[(e1["metode"] == meth) & (e1["protokol"] == "waktu") & (e1["sumber"] == p)]["akurasi"].iloc[0]
            v2 = e1[(e1["metode"] == meth) & (e1["protokol"] == f"orang_baru_{p}")]["akurasi"].iloc[0]
            kontras.append({"eksperimen": "E1 tingkat 1->2", "metode": meth, "kelompok": p, "awal": v1, "akhir": v2,
                            "selisih": v2 - v1})
        for meth in [f"{k}_probe" for k in PROBES] + ["1nn_32px"]:
            sub = e3[(e3["orang_uji"] == p) & (e3["metode"] == meth)]
            ii = sub[sub["data_latih"] == "1_kaggle+1_orang"]["akurasi"].mean()
            iii = sub[sub["data_latih"] == "2b_kaggle+2_orang_separuh"]["akurasi"].iloc[0]
            kontras.append({"eksperimen": "E3 (ii)->(iii') ukuran sama", "metode": meth, "kelompok": p, "awal": ii,
                            "akhir": iii, "selisih": iii - ii})
    for meth in [f"{k}_probe" for k in PROBES] + ["1nn_32px"]:
        b = e2[(e2["metode"] == meth) & (e2["protokol"] == "asla_waktu")]["akurasi"].iloc[0]
        c = e2[(e2["metode"] == meth) & e2["protokol"].str.startswith("asla_orang_baru_")]["akurasi"]
        lo, hi = t_interval(c.to_numpy())
        kontras.append({"eksperimen": "E2 (b)->(c)", "metode": meth, "kelompok": "5 orang ASL-A", "awal": b,
                        "akhir": c.mean(), "selisih": c.mean() - b, "akhir_t_lo": lo, "akhir_t_hi": hi})
    main_e4 = e4s.iloc[0]
    kontras.append({"eksperimen": "E4 validasi vs uji (di dalam orang)", "metode": "cnn_tl_finetune",
                    "kelompok": f"{int(main_e4['n_run'])} run", "awal": np.nan, "akhir": np.nan,
                    "selisih": main_e4["rho"], "p_permutasi": main_e4["p"]})

    outs = {"fm_tangga": e1, "fm_tingkat3": t3, "fm_asla_tangga": e2, "fm_asla_kembaran": pd.DataFrame(e2_dup),
            "fm_keragaman_orang": e3, "fm_pilihan_C": pd.DataFrame(infos), "fm_zeroshot_sebaran": pd.DataFrame(zs_hist),
            "val_vs_uji": e4, "val_vs_uji_ringkas": e4s, "fm_kontras_utama": pd.DataFrame(kontras)}
    for name, t in outs.items():
        num = t.select_dtypes("number").columns
        t[num] = t[num].round(4)
        t.to_csv(OUT / f"{name}.csv", index=False)
    print("\nKontras utama:")
    print(outs["fm_kontras_utama"].to_string(index=False))
    print("\nTingkat 3:")
    print(t3[t3["orientasi"] == "asli"].to_string(index=False))
    print("\nE4:")
    print(e4s.to_string(index=False))
    print("DONE: foundation_probe")


if __name__ == "__main__":
    main()
