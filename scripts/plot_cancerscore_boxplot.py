#!/usr/bin/env python3
"""
plot_cancerscore_boxplot.py

binary_pan_cancer 모델의 cancer score boxplot with jitter.
X: Split_F (Train / Test), hue: CancerType

Usage:
  python3 scripts/plot_cancerscore_boxplot.py --tag autosome
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

CANCER_ORDER = ["healthy", "colon", "gastric", "lung", "liver", "ovarian", "pancreas"]
CANCER_PALETTE = {
    "healthy":  "#A8A8A8",
    "colon":    "#E64B35",
    "gastric":  "#4DBBD5",
    "lung":     "#00A087",
    "liver":    "#3C5488",
    "ovarian":  "#F39B7F",
    "pancreas": "#8491B4",
}


def load_scores_from_attention(attn_dir, sample_list):
    records = []
    for _, row in sample_list.iterrows():
        fpath = os.path.join(attn_dir, f"{row['sample_name']}_attention.npz")
        if not os.path.exists(fpath):
            continue
        d = np.load(fpath, allow_pickle=True)
        records.append({
            "sample_name": row["sample_name"],
            "tumor_type":  row["tumor_type"],
            "Split_F":     row["Split_F"],
            "score":       float(d["score"]),
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="autosome")
    args = parser.parse_args()

    tag       = args.tag
    task_name = f"binary_pan_cancer_{tag}" if tag else "binary_pan_cancer"
    attn_dir  = os.path.join(PROJECT_ROOT, "results", task_name, "attention")
    out_dir   = os.path.join(PROJECT_ROOT, "results", task_name, "figures")
    os.makedirs(out_dir, exist_ok=True)

    # 샘플 리스트 (Train + Test)
    sample_df = pd.read_csv(
        os.path.join(PROJECT_ROOT, "resource", "marker_ref_processed", "sample_list_cfDNA.tsv"),
        sep="\t"
    )

    records = load_scores_from_attention(attn_dir, sample_df)
    df = pd.DataFrame(records)
    print(f"Loaded: {len(df)} samples  (Train={len(df[df.Split_F=='Train'])}, Test={len(df[df.Split_F=='Test'])})")

    # 암종 순서
    df["tumor_type"] = pd.Categorical(df["tumor_type"], categories=CANCER_ORDER, ordered=True)
    df = df.sort_values("tumor_type")

    # ── Plot ─────────────────────────────────────────────────────────
    splits = ["Train", "Test"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    fig.suptitle("binary_pan_cancer — Cancer Score by CancerType", fontsize=14, y=1.01)

    for ax, split in zip(axes, splits):
        sub = df[df["Split_F"] == split]
        if sub.empty:
            ax.set_title(f"{split} (no data)")
            continue

        # boxplot
        sns.boxplot(
            data=sub,
            x="tumor_type", y="score",
            order=CANCER_ORDER,
            palette=CANCER_PALETTE,
            width=0.5,
            fliersize=0,
            linewidth=1.2,
            ax=ax,
        )
        # jitter
        sns.stripplot(
            data=sub,
            x="tumor_type", y="score",
            order=CANCER_ORDER,
            palette=CANCER_PALETTE,
            size=2.5, alpha=0.5, jitter=True,
            ax=ax,
        )

        ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title(f"{split}  (n={len(sub)})", fontsize=12)
        ax.set_xlabel("Cancer Type", fontsize=10)
        ax.set_ylabel("Cancer Score" if split == "Train" else "", fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.tick_params(axis="x", rotation=30)

        # N per group annotation
        for i, ct in enumerate(CANCER_ORDER):
            n = len(sub[sub["tumor_type"] == ct])
            ax.text(i, 1.02, f"n={n}", ha="center", va="bottom", fontsize=7, color="gray")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "cancerscore_boxplot_by_split.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
