import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper.common import OUT, out_dir

FIG = out_dir("figures")
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = {"mobilenet_v2": ("#2a78d6", "o", "MobileNetV2"), "mobilenet_v3_large": ("#eb6834", "s", "MobileNetV3-L"),
          "resnet50": ("#1baf7a", "^", "ResNet50"), "efficientnet_b0": ("#eda100", "D", "EfficientNet-B0")}
LEVELS = ["Random\nsplit", "Time split\n(same recording)", "New\nsigner", "New dataset\n(ASL-A)"]
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def ladder():
    summ = pd.read_csv(OUT / "tangga_ringkas.csv")
    nn = pd.read_csv(OUT / "ladder_1nn.csv")
    l3 = pd.read_csv(OUT / "ladder_tingkat3_f04.csv")
    l3 = l3[l3["orientasi"] == "asli"]
    group = ["steven", "chela", "gea"]

    def model_curve(m):
        g = summ[(summ["model"] == m) & (summ["sumber"] == "rata2_3_orang")].set_index("tingkat")["akurasi_24_huruf"]
        t3 = l3[(l3["model"] == m) & (l3["kelas"] == 26)]["akurasi_terdeteksi"].iloc[0]
        return [g[0], g[1], g[2], t3]

    fm = OUT / "fm_tangga.csv"
    if fm.exists():
        f = pd.read_csv(fm)
        f = f[f["metode"] == "1nn_32px"]
        t3 = pd.read_csv(OUT / "fm_tingkat3.csv")
        nn_curve = [f[(f["protokol"] == "acak") & f["sumber"].isin(group)]["akurasi_24_huruf"].mean(),
                    f[(f["protokol"] == "waktu") & f["sumber"].isin(group)]["akurasi_24_huruf"].mean(),
                    f[f["protokol"].str.startswith("orang_baru_")]["akurasi_24_huruf"].mean(),
                    t3[(t3["metode"] == "1nn_32px") & (t3["orientasi"] == "asli")]["akurasi_terdeteksi"].iloc[0]]
    else:
        nn_curve = [nn[(nn["tingkat"] == 0) & nn["sumber_uji"].isin(group)]["akurasi_1nn_26"].mean(),
                    nn[(nn["tingkat"] == 1) & nn["sumber_uji"].isin(group)]["akurasi_1nn_26"].mean(),
                    nn[nn["tingkat"] == 2]["akurasi_1nn_26"].mean(),
                    l3[(l3["model"] == "1nn_32px") & (l3["kelas"] == 26)]["akurasi_terdeteksi"].iloc[0]]
    curves = {m: model_curve(m) for m in SERIES}
    curves["cnn_scratch"] = model_curve("cnn_scratch")

    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    style(ax)
    x = np.arange(4)
    for m, (c, mk, lab) in SERIES.items():
        ax.plot(x, 100 * np.array(curves[m]), color=c, marker=mk, markersize=4.5, linewidth=1.4, label=lab,
                markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3)
    ax.plot(x, 100 * np.array(curves["cnn_scratch"]), color=INK2, marker="v", markersize=4.5, linewidth=1.1,
            linestyle="--", label="CNN (scratch)", zorder=2)
    ax.plot(x, 100 * np.array(nn_curve), color=MUTED, marker="x", markersize=4.5, linewidth=1.1, linestyle=":",
            label="1-NN (pixels)", zorder=2)
    ax.axhline(100 / 26, color=AXIS, linewidth=0.8, zorder=1)
    ax.text(3.05, 100 / 26 + 1.5, "chance", color=MUTED, fontsize=7, ha="right")
    ax.set_xticks(x, LEVELS, fontsize=7)
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Accuracy (%)")
    tl = np.array([curves[m] for m in SERIES])
    for i, ha in zip(range(4), ["center", "center", "center", "right"]):
        ax.text(i + (0.12 if i == 3 else 0), 100 * tl[:, i].max() + 4,
                f"{100 * tl[:, i].min():.0f}–{100 * tl[:, i].max():.0f}%", fontsize=7, color=INK, ha=ha)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left", ncol=2, handlelength=2.2, columnspacing=0.8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig1_evaluation_ladder.{ext}", dpi=300)
    plt.close(fig)
    rows = {**{SERIES[m][2]: curves[m] for m in SERIES}, "CNN (scratch)": curves["cnn_scratch"], "1-NN": nn_curve}
    pd.DataFrame(rows, index=["level0_random", "level1_time", "level2_new_signer", "level3_asl_a"]).mul(100).round(1)\
        .to_csv(FIG / "fig1_data.csv")


def duplicates():
    d = pd.read_csv(OUT / "dhash_terdekat.csv")
    a = pd.read_csv(OUT / "asl_a_dhash_f04.csv")
    sets = [d[d["tingkat"] == 0]["d_huruf_sama"], d[d["tingkat"] == 1]["d_huruf_sama"],
            d[d["tingkat"] == 2]["d_huruf_sama"], a["d_huruf_sama"]]
    names = ["Random split", "Time split", "New signer", "New dataset"]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    style(ax)
    grid = np.arange(0, 33)
    for v, n, c in zip(sets, names, RAMP):
        v = np.asarray(v)
        ax.plot(grid, [100 * (v <= g).mean() for g in grid], color=c, linewidth=1.4, drawstyle="steps-post", label=n)
    ax.legend(title="Test set", title_fontsize=7, fontsize=7, frameon=False, loc="center",
              bbox_to_anchor=(0.43, 0.42), handlelength=1.6)
    ax.axvline(6, color=AXIS, linewidth=0.8, linestyle="--")
    ax.text(6.4, 4, "near-duplicate\nthreshold (6)", color=MUTED, fontsize=6.5)
    ax.set_xlim(0, 32)
    ax.set_ylim(0, 105)
    ax.set_xlabel("dHash distance to nearest training image of the same letter")
    ax.set_ylabel("Test images (%)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig2_near_duplicates.{ext}", dpi=300)
    plt.close(fig)
    pd.DataFrame({n: [100 * (np.asarray(v) <= 0).mean(), 100 * (np.asarray(v) <= 6).mean(), float(np.median(v))]
                  for v, n in zip(sets, names)}, index=["pct_d0", "pct_d_le6", "median_d"]).round(1)\
        .to_csv(FIG / "fig2_data.csv")


if __name__ == "__main__":
    ladder()
    duplicates()
    print("DONE:", FIG)
