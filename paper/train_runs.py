import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T

from paper.common import DATA_ROOT, DISPLAY, MODELS, OUT, PEOPLE, build_model as build_plain
from paper.common import assert_disjoint, load_canvas, load_manifest, random_split

IMG_SIZE = 224
ROT_DEG, ZOOM_RANGE, BRIGHTNESS = 15, (0.9, 1.15), 0.3
BATCH_SIZE = 32
LR_STAGE1, EPOCHS_STAGE1, PATIENCE_STAGE1 = 1e-3, 10, 3
LR_STAGE2, EPOCHS_STAGE2, PATIENCE_STAGE2 = 1e-4, 20, 5
LR_SCRATCH, EPOCHS_SCRATCH, PATIENCE_SCRATCH = 1e-3, 30, 6
UNFREEZE_FRACTION, FREEZE_BN = 0.5, True
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SUSPICIOUS_NEW_PERSON = 0.90


TL_MODELS = [m for m in MODELS if m != "cnn_scratch"]
PLANS = {

    "R0": [("orang_baru", 42, False, "gea", ["mobilenet_v2"])],
    "D1": [("acak", 42, False, None, MODELS)],
    "D3": [("orang_baru", s, False, p, MODELS) for s in (1, 2) for p in PEOPLE],

    "D2": [("orang_baru", s, True, p, TL_MODELS) for s in (42, 1, 2) for p in PEOPLE],
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"
torch.backends.cudnn.benchmark = True
BN_TYPES = nn.modules.batchnorm._BatchNorm
IMAGE_CACHE = {}


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def transforms(flip):
    aug = [T.Resize((IMG_SIZE, IMG_SIZE))]
    if flip:
        aug.append(T.RandomHorizontalFlip(p=0.5))
    aug += [T.RandomAffine(degrees=ROT_DEG, scale=ZOOM_RANGE, fill=(255, 255, 255)),
            T.ColorJitter(brightness=BRIGHTNESS), T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(aug), T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])


def cached_image(path):
    key = str(path)
    if key not in IMAGE_CACHE:
        IMAGE_CACHE[key] = load_canvas(path).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return IMAGE_CACHE[key]


class ASLDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.labels = self.frame["label_id"].to_numpy()
        self.images = [cached_image(DATA_ROOT / p) for p in self.frame["relpath"]]

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        return self.transform(self.images[i]), int(self.labels[i])


def make_loader(frame, transform, shuffle, seed):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ASLDataset(frame, transform), batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0,
                      pin_memory=USE_AMP, generator=g)


def build_model(name):
    if name == "cnn_scratch":
        return build_plain("cnn_scratch")
    m = models.get_model(name, weights="IMAGENET1K_V1")
    if name == "resnet50":
        m.fc = nn.Linear(m.fc.in_features, 26)
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 26)
    return m


def get_head(model, name):
    if name == "cnn_scratch":
        return model.head
    return model.fc if name == "resnet50" else model.classifier


def set_trainable(model, name, stage):
    for p in model.parameters():
        p.requires_grad = (stage == "all")
    if stage == "all":
        return
    for p in get_head(model, name).parameters():
        p.requires_grad = True
    if stage == "finetune":
        leaves = [m for m in model.modules() if len(list(m.children())) == 0 and len(list(m.parameters(recurse=False))) > 0]
        k = int(round(len(leaves) * UNFREEZE_FRACTION))
        for m in leaves[len(leaves) - k:]:
            if FREEZE_BN and isinstance(m, BN_TYPES):
                continue
            for p in m.parameters():
                p.requires_grad = True


def set_train_mode(model, name, stage):
    if stage == "head":
        model.eval()
        get_head(model, name).train()
    else:
        model.train()
        if FREEZE_BN and name != "cnn_scratch":
            for m in model.modules():
                if isinstance(m, BN_TYPES):
                    m.eval()


def train_epoch(model, name, stage, loader, optimizer, scaler, criterion):
    set_train_mode(model, name, stage)
    tot_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        tot_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / n, correct / n


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), 1).cpu()); targets.append(y)
    return torch.cat(probs).numpy(), torch.cat(targets).numpy()


@torch.no_grad()
def evaluate_balanced(model, loader):
    model.eval()
    losses, hits = [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(x)
        losses.append(nn.functional.cross_entropy(logits.float(), y, reduction="none").cpu())
        hits.append((logits.argmax(1) == y).cpu())
    losses, hits = torch.cat(losses).numpy(), torch.cat(hits).numpy().astype(float)
    sources = loader.dataset.frame["source"].to_numpy()
    groups = [sources == s for s in np.unique(sources)]
    return float(np.mean([losses[g].mean() for g in groups])), float(np.mean([hits[g].mean() for g in groups]))


def fit_stage(model, name, stage, tag, lr, max_epochs, patience, ckpt_path, loaders, run_id, start_best=None):
    tr_loader, va_loader = loaders
    set_trainable(model, name, stage)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    criterion = nn.CrossEntropyLoss()
    best, bad, hist, best_row = (start_best["val_loss"] if start_best else float("inf")), 0, [], start_best
    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, name, stage, tr_loader, optimizer, scaler, criterion)
        if not math.isfinite(tr_loss):
            print(f"ALERT: {run_id} {tag} ep {ep} loss tidak terhingga ({tr_loss})", flush=True)
            raise FloatingPointError("loss NaN/inf")
        va_loss, va_acc = evaluate_balanced(model, va_loader)
        row = dict(stage=tag, epoch=ep, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc,
                   seconds=time.time() - t0)
        hist.append(row)
        if va_loss < best - 1e-4:
            best, bad, best_row = va_loss, 0, row
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
        print(f"METRIC: {run_id} {tag} ep {ep} loss {tr_loss:.4f}/{va_loss:.4f} acc {tr_acc:.4f}/{va_acc:.4f} "
              f"({row['seconds']:.0f}s)", flush=True)
        if bad >= patience:
            print(f"EARLY_STOP: {run_id} {tag} ep {ep} (val tidak membaik {patience} epoch)", flush=True)
            break
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return hist, best_row


def run_one(name, out_dir, loaders, seed, meta, quick=False):
    out_dir, ckpt_dir = Path(out_dir), Path(out_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / f"result_{name}.json"
    run_id = f"{meta['protokol']}|seed{seed}|flip{int(meta['flip'])}|{meta['orang'] or 'semua'}|{name}"
    if res_path.exists():
        print(f"Lewati {run_id}: hasil sudah ada", flush=True)
        return json.loads(res_path.read_text())
    tr_loader, va_loader, te_loader = loaders
    seed_everything(seed)
    tr_loader.generator.manual_seed(seed)
    t_start = time.time()
    model = build_model(name).to(device)
    final_ckpt = ckpt_dir / f"{name}_best.pt"
    e1, e2, es = (1, 1, 1) if quick else (EPOCHS_STAGE1, EPOCHS_STAGE2, EPOCHS_SCRATCH)
    res = {"name": name, **meta, "seed": seed}
    if name != "cnn_scratch":
        h1, b1 = fit_stage(model, name, "head", "tahap1", LR_STAGE1, e1, PATIENCE_STAGE1,
                           ckpt_dir / f"{name}_stage1.pt", (tr_loader, va_loader), run_id)
        shutil.copy(ckpt_dir / f"{name}_stage1.pt", final_ckpt)
        h2, b2 = fit_stage(model, name, "finetune", "tahap2", LR_STAGE2, e2, PATIENCE_STAGE2, final_ckpt,
                           (tr_loader, va_loader), run_id, start_best=b1)
        hist, best = h1 + h2, b2
        res.update(epochs_stage1=len(h1), epochs_stage2=len(h2), final_stage=b2["stage"])
    else:
        hist, best = fit_stage(model, name, "all", "scratch", LR_SCRATCH, es, PATIENCE_SCRATCH, final_ckpt,
                               (tr_loader, va_loader), run_id)
        res["epochs_scratch"] = len(hist)
    train_minutes = (time.time() - t_start) / 60

    probs, y = predict(model, te_loader)
    p = probs.argmax(1)
    correct = (p == y).astype(float)
    src = te_loader.dataset.frame["source"].to_numpy()
    _, _, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    np.savez_compressed(out_dir / f"test_pred_{name}.npz", y=y, p=p, probs=probs.astype(np.float16),
                        relpath=te_loader.dataset.frame["relpath"].to_numpy().astype(str))
    pd.DataFrame(hist).to_csv(out_dir / f"history_{name}.csv", index=False)
    res.update(best_val_loss=best["val_loss"], best_val_acc=best["val_acc"], test_acc=float(correct.mean()),
               test_f1_macro=float(f1), test_acc_by_source={s: float(correct[src == s].mean()) for s in np.unique(src)},
               n_test=int(len(y)), train_minutes=train_minutes)
    res_path.write_text(json.dumps(res, indent=2))
    if meta["protokol"] == "orang_baru" and res["test_acc"] > SUSPICIOUS_NEW_PERSON:
        print(f"WARN: SKOR MENCURIGAKAN {run_id} akurasi orang baru {res['test_acc']:.4f}", flush=True)
    print(f"DONE: {run_id} val {best['val_acc']:.4f} uji {res['test_acc']:.4f} F1 {f1:.4f} "
          f"({train_minutes:.1f} menit)", flush=True)
    del model
    if USE_AMP:
        torch.cuda.empty_cache()
    return res


def loaders_for(df, protocol, person, seed, flip):
    train_tf, eval_tf = transforms(flip)
    if protocol == "acak":
        rs = random_split(df, 42)
        tr, va, te = df[rs == "train"], df[rs == "val"], df[rs == "test"]
    else:
        others = df[df["source"] != person]
        tr, va, te = others[others["split"] == "train"], others[others["split"] == "val"], df[df["source"] == person]
        assert person not in set(tr["source"]) | set(va["source"])
    assert_disjoint(tr["relpath"], te["relpath"], f"{protocol} latih-uji")
    assert_disjoint(va["relpath"], te["relpath"], f"{protocol} val-uji")
    return (make_loader(tr, train_tf, True, seed), make_loader(va, eval_tf, False, seed),
            make_loader(te, eval_tf, False, seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plans", nargs="*", default=[])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(OUT / "runs"))
    args = ap.parse_args()
    df = load_manifest()
    out_root = Path(args.out)
    jobs = [j for k in args.plans for j in PLANS[k]]
    if args.smoke:
        df = (df.groupby(["source", "label_id", "split"], group_keys=False).head(4).reset_index(drop=True))
        jobs = [("acak", 42, False, None, ["cnn_scratch", "mobilenet_v2"]),
                ("orang_baru", 1, True, "gea", ["cnn_scratch", "mobilenet_v2"])]
    print(f"Perangkat: {device} | {sum(len(j[4]) for j in jobs)} run | keluaran {out_root}", flush=True)
    t0 = time.time()
    for protocol, seed, flip, person, models_ in jobs:
        sub = out_root / protocol / f"flip{int(flip)}" / f"seed{seed}" / (person or "semua")
        loaders = loaders_for(df, protocol, person, seed, flip)
        for name in models_:
            meta = {"protokol": protocol, "flip": flip, "orang": person}
            run_one(name, sub, loaders, seed, meta, quick=args.smoke)
    print(f"DONE: semua run selesai ({(time.time() - t0) / 60:.1f} menit)", flush=True)


if __name__ == "__main__":
    main()
