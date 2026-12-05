import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

DATA_ROOT = REPO / "data"
OUT_FULL = REPO / "outputs" / "full"
OUT = REPO / "outputs" / "paper"
MANIFEST = OUT_FULL / "split_manifest.csv"
CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
MODELS = ["cnn_scratch", "mobilenet_v2", "mobilenet_v3_large", "resnet50", "efficientnet_b0"]
TL_MODELS = MODELS[1:]
DISPLAY = {"cnn_scratch": "CNN dari nol", "mobilenet_v2": "MobileNetV2", "mobilenet_v3_large": "MobileNetV3-Large",
           "resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0"}
PEOPLE = ["steven", "chela", "gea"]
IMG_SIZE, NN_SIZE, CANVAS_SIZE, HAND_MARGIN = 224, 32, 300, 0.13
SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)


def out_dir(*parts):
    d = OUT.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_manifest():
    return pd.read_csv(MANIFEST)


def find_hand_box(rgb, border=6):
    a = np.asarray(rgb).astype(np.int16)
    mask = (a[..., 0] > 170) & (a[..., 1] < 90) & (a[..., 2] < 90)
    mask[:border, :] = mask[-border:, :] = False
    mask[:, :border] = mask[:, -border:] = False
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    ids = np.arange(1, n + 1)
    sizes = ndimage.sum_labels(mask, labels, index=ids)
    keep = ids[(sizes >= 4) & (sizes <= 1000)]
    if len(keep) == 0 or sizes[keep - 1].sum() < 60:
        return None
    ys, xs = np.nonzero(np.isin(labels, keep))
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def standardize_photo(rgb):
    W, H = rgb.size
    edge = 5
    box = find_hand_box(rgb)
    if box is None:
        x0, y0, x1, y1 = edge, edge, W - 1 - edge, H - 1 - edge
    else:
        x0, y0, x1, y1 = box
        m = int(round(HAND_MARGIN * max(x1 - x0, y1 - y0)))
        x0, y0 = max(edge, x0 - m), max(edge, y0 - m)
        x1, y1 = min(W - 1 - edge, x1 + m), min(H - 1 - edge, y1 + m)
    crop = rgb.crop((x0, y0, x1 + 1, y1 + 1))
    scale = CANVAS_SIZE / max(crop.size)
    nw, nh = max(1, round(crop.size[0] * scale)), max(1, round(crop.size[1] * scale))
    crop = crop.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), (255, 255, 255))
    px, py = (CANVAS_SIZE - nw) // 2, (CANVAS_SIZE - nh) // 2
    canvas.paste(crop, (px, py))
    ImageDraw.Draw(canvas).rectangle([px, py, px + nw - 1, py + nh - 1], outline=(255, 0, 255), width=3)
    return canvas


def load_canvas(path):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if Path(path).name.startswith("foto_"):
            return standardize_photo(rgb)
        return rgb.copy()


def model_input(canvas):
    return canvas.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def rgb32(canvas):
    return np.asarray(canvas.resize((NN_SIZE, NN_SIZE), Image.BILINEAR), dtype=np.float32).ravel() / 255


POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash64(img):
    g = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(np.packbits(bits).view('>u8')[0]):016x}"


def hashes(hex_list):
    return np.array([int(x, 16) for x in hex_list], dtype=np.uint64)


def hamming_min(h_test, h_train, chunk=256):
    dmin = np.empty(len(h_test), np.int16)
    arg = np.empty(len(h_test), np.int64)
    for s in range(0, len(h_test), chunk):
        x = np.bitwise_xor(h_test[s:s + chunk, None], h_train[None, :])
        d = POP8[x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8)].sum(axis=2)
        arg[s:s + chunk] = d.argmin(1)
        dmin[s:s + chunk] = d.min(1)
    return dmin, arg


def nearest_neighbor(X_train, y_train, X_test, chunk=256):
    norms = (X_train ** 2).sum(1)
    return np.concatenate([y_train[(norms - 2 * X_test[i:i + chunk] @ X_train.T).argmin(1)]
                           for i in range(0, len(X_test), chunk)])


def random_split(df, seed=SEED):
    out = pd.Series("buffer", index=df.index, dtype=object)
    rng = np.random.RandomState(seed)
    for _, g in df.groupby(["source", "label_id"]):
        used = g[g["split"] != "buffer"]
        idx = used.index.to_numpy().copy()
        rng.shuffle(idx)
        n_tr, n_va = int((used["split"] == "train").sum()), int((used["split"] == "val").sum())
        out.loc[idx] = ["train"] * n_tr + ["val"] * n_va + ["test"] * (len(idx) - n_tr - n_va)
    return out


def assert_disjoint(train_relpaths, test_relpaths, what=""):
    both = set(train_relpaths) & set(test_relpaths)
    assert not both, f"KEBOCORAN {what}: {len(both)} gambar uji ada di data latih, mis. {sorted(both)[:3]}"


def build_model(name):
    import torch.nn as nn
    from torchvision import models

    class ScratchCNN(nn.Module):
        def __init__(self, num_classes, widths=(32, 64, 128, 256), p_drop=0.3):
            super().__init__()
            layers, c_in = [], 3
            for w in widths:
                layers += [nn.Conv2d(c_in, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                           nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                           nn.MaxPool2d(2)]
                c_in = w
            self.features = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p_drop),
                                      nn.Linear(c_in, num_classes))

        def forward(self, x):
            return self.head(self.features(x))

    if name == "cnn_scratch":
        return ScratchCNN(26)
    m = models.get_model(name, weights=None)
    if name == "resnet50":
        m.fc = nn.Linear(m.fc.in_features, 26)
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 26)
    return m


def load_model(name, ckpt, device):
    import torch
    m = build_model(name).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.eval()
    return m


def predict_probs(model, images, device, flip=False, batch=64):
    import torch
    from torchvision import transforms as T
    tf = T.Compose([T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    out = []
    with torch.no_grad():
        for s in range(0, len(images), batch):
            x = torch.stack([tf(ImageOps.mirror(im) if flip else im) for im in images[s:s + batch]]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out)
