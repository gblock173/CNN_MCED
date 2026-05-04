#!/usr/bin/env python3
"""
plot_clustermap_attention.py

binary_pan_cancer 모델의 Test set 샘플별 attention clustermap.
행: 샘플, 열: top-variable regions, row color: CancerType

Usage:
  python3 scripts/plot_clustermap_attention.py --tag autosome
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="autosome")
    parser.add_argument("--top_n", type=int, default=500,
                        help="Top N most variable regions to display")
    parser.add_argument("--min_score", type=float, default=0.0,
                        help="Min cancer score filter (0=all samples)")
    args = parser.parse_args()

    tag = args.tag
    task_name = f"binary_pan_cancer_{tag}" if tag else "binary_pan_cancer"
    attn_dir = os.path.join(PROJECT_ROOT, "results", task_name, "attention")
    out_dir = os.path.join(PROJECT_ROOT, "results", task_name, "figures")
    os.makedirs(out_dir, exist_ok=True)

    # 샘플 리스트 (Test)
    sample_file = os.path.join(PROJECT_ROOT, "resource", "marker_ref_processed",
                               "sample_list_cfDNA.tsv")
    sample_df = pd.read_csv(sample_file, sep="\t")
    test_df = sample_df[sample_df["Split_F"] == "Test"].copy()

    # attention 로드
    records = []
    for _, row in test_df.iterrows():
        sid = row["sample_name"]
        fpath = os.path.join(attn_dir, f"{sid}_attention.npz")
        if not os.path.exists(fpath):
            continue
        d = np.load(fpath, allow_pickle=True)
        score = float(d["score"])
        if args.min_score > 0 and row["tumor_type"] != "healthy" and score < args.min_score:
            continue
        records.append({
            "sample_id": sid,
            "tumor_type": row["tumor_type"],
            "score": score,
            "attn": d["attn_weights"],
        })

    print(f"Loaded {len(records)} samples")

    # 매트릭스 구성 (samples × regions)
    attn_matrix = np.stack([r["attn"] for r in records])  # (N, 5288)
    sample_ids  = [r["sample_id"] for r in records]
    tumor_types = [r["tumor_type"] for r in records]

    print(f"Matrix shape: {attn_matrix.shape}")

    # Top-N most variable regions
    variances = attn_matrix.var(axis=0)
    top_idx = np.argsort(variances)[::-1][:args.top_n]
    attn_top = attn_matrix[:, top_idx]

    # log1p transform + clip at 99th percentile for visualization
    attn_top = np.log1p(attn_top * 1000)  # scale up before log
    p99 = np.percentile(attn_top, 99)
    attn_top = np.clip(attn_top, 0, p99)

    # z-score per sample (row-wise) to highlight relative pattern
    row_mean = attn_top.mean(axis=1, keepdims=True)
    row_std  = attn_top.std(axis=1, keepdims=True) + 1e-8
    attn_top = (attn_top - row_mean) / row_std
    attn_top = np.clip(attn_top, -3, 3)

    # DataFrame
    df_plot = pd.DataFrame(attn_top, index=sample_ids)

    # Row colors by CancerType
    row_colors = pd.Series(
        [CANCER_PALETTE.get(t, "#000000") for t in tumor_types],
        index=sample_ids,
        name="CancerType"
    )

    # 샘플 정렬 (CancerType 순서대로)
    order_map = {t: i for i, t in enumerate(CANCER_ORDER)}
    sort_key = [order_map.get(t, 99) for t in tumor_types]
    sorted_idx = np.argsort(sort_key, kind="stable")
    df_plot   = df_plot.iloc[sorted_idx]
    row_colors = row_colors.iloc[sorted_idx]

    print(f"Plotting clustermap (top {args.top_n} variable regions)...")

    g = sns.clustermap(
        df_plot,
        row_cluster=True,
        col_cluster=True,
        row_colors=row_colors,
        cmap="RdBu_r",
        center=0,
        vmin=-3, vmax=3,
        xticklabels=False,
        yticklabels=False,
        figsize=(14, 10),
        cbar_kws={"label": "Attention (z-score, log1p)"},
        dendrogram_ratio=(0.15, 0.1),
        colors_ratio=0.03,
    )

    g.ax_heatmap.set_xlabel(f"Regions (top {args.top_n} by variance)", fontsize=11)
    g.ax_heatmap.set_ylabel("Samples (Test set)", fontsize=11)
    g.fig.suptitle(
        f"binary_pan_cancer — per-sample attention clustermap\n"
        f"(n={len(records)}, top {args.top_n} variable regions)",
        y=1.01, fontsize=13
    )

    # Legend
    legend_handles = [
        Patch(facecolor=CANCER_PALETTE[ct], label=ct)
        for ct in CANCER_ORDER if ct in set(tumor_types)
    ]
    g.ax_heatmap.legend(
        handles=legend_handles,
        title="Cancer Type",
        bbox_to_anchor=(1.18, 1.0),
        loc="upper left",
        borderaxespad=0,
        frameon=True,
        fontsize=9,
    )

    out_path = os.path.join(out_dir, f"clustermap_attention_top{args.top_n}.png")
    g.fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")

    # 암종별 샘플 수 출력
    from collections import Counter
    ct_counts = Counter(tumor_types)
    print("\nSamples per cancer type:")
    for ct in CANCER_ORDER:
        if ct in ct_counts:
            print(f"  {ct:<12}: {ct_counts[ct]}")


if __name__ == "__main__":
    main()
