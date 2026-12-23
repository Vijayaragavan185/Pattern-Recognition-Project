"""Step 7 - Figures for the Review 2 slides (large fonts for projection).

Usage:  python make_figures.py <results_dir> <out_dir>
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CLASSES = ["Normal", "DoS", "Fuzzy", "Gear spoof", "RPM spoof"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # validated categorical order
ONE = "#2a78d6"; TWO = "#eb6834"
INK, MUTED, GRID = "#1F2430", "#5B6472", "#E3E7EE"
PRETTY = {
    "msg_rate": "Messages per second", "gap_mean": "Avg gap between messages", "gap_std": "Spread of gaps",
    "gap_min": "Smallest gap", "id_gap_mean": "Avg gap, same ID", "id_gap_std": "Spread of gap, same ID",
    "twin_timing_dev": "Timing vs twin", "twin_too_early": "Too-early messages (twin)",
    "unique_ids": "Number of different IDs", "id_entropy": "ID randomness (entropy)",
    "top_id_share": "Share of most common ID", "min_id": "Smallest ID (priority)",
    "twin_unknown_id": "Unknown IDs (twin)", "byte_mean": "Avg byte value", "byte_std": "Spread of byte values",
    "dlc_mean": "Avg data length", "short_msgs": "Short messages", "payload_change": "Data change between messages",
    "zero_payload": "All-zero messages", "twin_out_of_range": "Values outside normal (twin)",
    "twin_id_mix_dist": "ID mix vs twin",
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": "#BFC6D1",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})


def pretty(n):
    return PRETTY.get(n, f"Share of ID 0x{n[3:]}" if n.startswith("id_") else n)


def clean(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    (ax.xaxis if grid_axis == "x" else ax.yaxis).grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main(rd, od):
    os.makedirs(od, exist_ok=True)
    R = json.load(open(f"{rd}/results.json"))
    M = R["models"]

    # 1. Wrong windows per 10,000 (supervised models), sorted best first
    keys = sorted(R["ranking"], key=lambda k: (1 - M[k]["accuracy"]))
    errs = [(1 - M[k]["accuracy"]) * 10000 for k in keys]
    labels = [M[k]["label"].split(" (")[0].replace("Gaussian ", "") for k in keys]
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    y = np.arange(len(keys))[::-1]
    ax.barh(y, errs, color=ONE, height=0.62)
    for yy, e in zip(y, errs):
        ax.text(e + max(errs) * 0.015, yy, f"{e:.0f}", va="center", fontsize=15, color=INK, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=15)
    ax.set_xlabel("Wrong windows per 10,000 test windows (lower is better)", fontsize=14)
    ax.set_xlim(0, max(errs) * 1.15); ax.tick_params(axis="y", length=0)
    clean(ax); save(fig, f"{od}/errors_per_10k.png")

    # 2. Confusion matrix of the chosen (best) model (row-normalised colour, counts written)
    C = np.array(M[R["best_model"]]["confusion"]); Cn = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{C[i, j]:,}", ha="center", va="center", fontsize=14,
                    color="white" if Cn[i, j] > 0.55 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(5)); ax.set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=14)
    ax.set_yticks(range(5)); ax.set_yticklabels(CLASSES, fontsize=14)
    ax.set_xlabel("Predicted class", fontsize=14); ax.set_ylabel("True class", fontsize=14)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, f"{od}/confusion_best.png")

    # 3. PCA and LDA 2-D views (small multiples, same colours)
    if os.path.exists(f"{rd}/views.npz"):
        make_views(rd, od)
    else:
        print("Skipping PCA/LDA plot: views.npz absent; run the full experiment to generate it.")

    # 4. Top-10 Random Forest features
    imp = R["rf_importance"][:10]
    fig, ax = plt.subplots(figsize=(6.3, 4.1))
    y = np.arange(len(imp))[::-1]
    ax.barh(y, [v * 100 for _, v in imp], color=ONE, height=0.62)
    for yy, (_, v) in zip(y, imp):
        ax.text(v * 100 + 0.2, yy, f"{v * 100:.1f}%", va="center", fontsize=13, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([pretty(n) for n, _ in imp], fontsize=14)
    ax.set_xlabel("Impurity-based feature importance (%)", fontsize=13); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(v for _, v in imp) * 118)
    clean(ax); save(fig, f"{od}/importance.png")

    make_unseen(R, od)
    print("figures written to", od)


def make_views(rd, od):
    V = np.load(f"{rd}/views.npz", allow_pickle=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for ax, key, title in ((axes[0], "pca", "PCA (unsupervised)"), (axes[1], "lda", "LDA (uses the labels)")):
        Z = V[key]
        for c in [0, 1, 2, 3, 4]:
            m = V["y"] == c
            ax.scatter(Z[m, 0], Z[m, 1], s=9, color=CAT[c], alpha=0.55, linewidths=0, label=CLASSES[c])
        ax.set_title(title, fontsize=16, color=INK, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#D5DAE2")
        lo, hi = np.percentile(Z, [0.5, 99.5], axis=0)
        pad = (hi - lo) * 0.08
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    h = [plt.Line2D([], [], marker="o", ls="", color=CAT[c], markersize=11, label=CLASSES[c]) for c in range(5)]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=15, bbox_to_anchor=(0.5, -0.07))
    save(fig, f"{od}/pca_lda.png")


def make_unseen(R, od):
    L = R["leave_one_attack_out"]
    att = ["DoS", "Fuzzy", "Gear", "RPM"]
    series = [("rf_flagged_as_attack", "Random Forest (never saw this attack)", CAT[0]),
              ("mlp_flagged_as_attack", "Neural network (never saw this attack)", CAT[1]),
              ("gmm_flagged_as_attack", "GMM (learned only normal traffic)", CAT[2])]
    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    x = np.arange(4); w = 0.26
    for k, (key, lab, col) in enumerate(series):
        vals = [100 * L[a][key] for a in att]
        bars = ax.bar(x + (k - 1) * (w + 0.02), vals, w, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, "100" if v >= 99.95 else ("0" if v == 0 else f"{v:.1f}"),
                    ha="center", fontsize=10.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["DoS", "Fuzzy", "Gear spoof", "RPM spoof"], fontsize=15)
    ax.set_ylim(0, 110); ax.set_ylabel("Attack windows caught (%)", fontsize=14)
    ax.legend(frameon=False, fontsize=14, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    ax.tick_params(axis="x", length=0)
    clean(ax, "y"); save(fig, f"{od}/unseen_attack.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
