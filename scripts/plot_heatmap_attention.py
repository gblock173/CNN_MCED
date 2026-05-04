#!/usr/bin/env python3
"""
plot_heatmap_attention.py

binary_pan_cancer Test set 샘플별 attention heatmap.
행: 샘플 (CancerType → Stage 순 정렬), 열: top-variable regions
Row color bars: CancerType, Stage

Usage:
  python3 scripts/plot_heatmap_attention.py --tag autosome
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.colors import BoundaryNorm, ListedColormap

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
STAGE_ORDER   = ["healthy", "1", "2", "3", "4", "Unknown", "benign"]
STAGE_PALETTE = {
    "healthy": "#A8A8A8",
    "1":       "#FEE8C8",
    "2":       "#FDBB84",
    "3":       "#E34A33",
    "4":       "#7F0000",
    "Unknown": "#CCCCCC",
    "benign":  "#DDDDFF",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag",     type=str, default="autosome")
    parser.add_argument("--top_n",   type=int, default=500)
    args = parser.parse_args()

    tag       = args.tag
    task_name = f"binary_pan_cancer_{tag}" if tag else "binary_pan_cancer"
    attn_dir  = os.path.join(PROJECT_ROOT, "results", task_name, "attention")
    out_dir   = os.path.join(PROJECT_ROOT, "results", task_name, "figures")
    os.makedirs(out_dir, exist_ok=True)

    # ── 샘플 메타 로드 ───────────────────────────────────────────────
    sample_df = pd.read_csv(
        os.path.join(PROJECT_ROOT, "resource", "marker_ref_processed", "sample_list_cfDNA.tsv"),
        sep="\t"
    )
    test_df = sample_df[sample_df["Split_F"] == "Test"].copy()

    # Stage join from ClinicalInformation
    clin = pd.read_excel(
        os.path.join(PROJECT_ROOT, "data", "15Cancer_sample_information_2603_ARPA_260407.xlsx"),
        sheet_name="ClinicalInformation"
    )[["LabID", "Stage"]]
    test_df["LabID"] = test_df["sample_name"].str.split("_").str[0]
    test_df = test_df.merge(clin, on="LabID", how="left")
    test_df["Stage"] = test_df["Stage"].fillna("Unknown").astype(str).str.strip()

    # ── Attention 로드 ───────────────────────────────────────────────
    records = []
    for _, row in test_df.iterrows():
        fpath = os.path.join(attn_dir, f"{row['sample_name']}_attention.npz")
        if not os.path.exists(fpath):
            continue
        d = np.load(fpath, allow_pickle=True)
        records.append({
            "sample_name": row["sample_name"],
            "tumor_type":  row["tumor_type"],
            "stage":       row["Stage"],
            "attn":        d["attn_weights"],
        })

    print(f"Loaded {len(records)} samples")
    df_meta = pd.DataFrame([{k: v for k, v in r.items() if k != "attn"} for r in records])
    attn_matrix = np.stack([r["attn"] for r in records])

    # ── Top-N variable regions ────────────────────────────────────────
    top_idx  = np.argsort(attn_matrix.var(axis=0))[::-1][:args.top_n]
    attn_top = attn_matrix[:, top_idx]

    # log1p + z-score per sample
    attn_top = np.log1p(attn_top * 1000)
    mu = attn_top.mean(axis=1, keepdims=True)
    sd = attn_top.std(axis=1,  keepdims=True) + 1e-8
    attn_top = np.clip((attn_top - mu) / sd, -3, 3)

    # ── 샘플 정렬: CancerType → Stage ────────────────────────────────
    ct_rank = {ct: i for i, ct in enumerate(CANCER_ORDER)}
    st_rank = {s: i for i, s in enumerate(STAGE_ORDER)}
    df_meta["_ct_rank"] = df_meta["tumor_type"].map(ct_rank).fillna(99)
    df_meta["_st_rank"] = df_meta["stage"].map(st_rank).fillna(99)
    order = df_meta.sort_values(["_ct_rank", "_st_rank"]).index
    attn_sorted = attn_top[order]
    meta_sorted = df_meta.loc[order].reset_index(drop=True)

    # ── 색상 배열 ────────────────────────────────────────────────────
    ct_colors = [CANCER_PALETTE.get(t, "#000") for t in meta_sorted["tumor_type"]]
    st_colors = [STAGE_PALETTE.get(s, "#888")  for s in meta_sorted["stage"]]

    # ── Figure ───────────────────────────────────────────────────────
    n_samples = len(attn_sorted)
    fig_h = max(8, n_samples * 0.015)
    fig = plt.figure(figsize=(16, fig_h))

    gs = gridspec.GridSpec(
        1, 4,
        width_ratios=[0.018, 0.018, 0.02, 1],
        wspace=0.01,
        left=0.05, right=0.88
    )

    # col 0: CancerType bar
    ax_ct = fig.add_subplot(gs[0])
    ct_arr = np.array([[matplotlib.colors.to_rgb(c)] for c in ct_colors])
    ax_ct.imshow(ct_arr, aspect="auto", interpolation="none")
    ax_ct.set_xticks([]); ax_ct.set_yticks([])
    ax_ct.set_xlabel("Type", fontsize=7, rotation=90, labelpad=2)

    # col 1: Stage bar
    ax_st = fig.add_subplot(gs[1])
    st_arr = np.array([[matplotlib.colors.to_rgb(c)] for c in st_colors])
    ax_st.imshow(st_arr, aspect="auto", interpolation="none")
    ax_st.set_xticks([]); ax_st.set_yticks([])
    ax_st.set_xlabel("Stage", fontsize=7, rotation=90, labelpad=2)

    # col 2: gap
    ax_gap = fig.add_subplot(gs[2])
    ax_gap.axis("off")

    # col 3: heatmap
    ax = fig.add_subplot(gs[3])
    im = ax.imshow(
        attn_sorted, aspect="auto", interpolation="none",
        cmap="RdBu_r", vmin=-3, vmax=3,
        origin="upper"
    )
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(f"Regions (top {args.top_n} by variance)", fontsize=10)
    ax.set_ylabel(f"Samples (Test, n={n_samples})", fontsize=10)

    # CancerType 경계선
    prev_ct = None
    for i, ct in enumerate(meta_sorted["tumor_type"]):
        if ct != prev_ct and i > 0:
            ax.axhline(i - 0.5, color="black", linewidth=0.8, alpha=0.7)
            ax_ct.axhline(i - 0.5, color="black", linewidth=0.8)
            ax_st.axhline(i - 0.5, color="black", linewidth=0.8)
        prev_ct = ct

    # Colorbar
    cbar_ax = fig.add_axes([0.90, 0.15, 0.012, 0.5])
    fig.colorbar(im, cax=cbar_ax, label="Attention (z-score)")

    # Legends (right side)
    leg_x = 0.905
    ct_handles = [Patch(color=CANCER_PALETTE[ct], label=ct)
                  for ct in CANCER_ORDER if ct in set(meta_sorted["tumor_type"])]
    st_present  = [s for s in STAGE_ORDER if s in set(meta_sorted["stage"])]
    st_handles  = [Patch(color=STAGE_PALETTE[s], label=f"Stage {s}" if s not in ("healthy","Unknown","benign") else s)
                   for s in st_present]

    leg1 = fig.legend(handles=ct_handles, title="Cancer Type",
                      bbox_to_anchor=(leg_x + 0.07, 0.92), loc="upper left",
                      fontsize=8, title_fontsize=9, frameon=True)
    fig.add_artist(leg1)
    fig.legend(handles=st_handles, title="Stage",
               bbox_to_anchor=(leg_x + 0.07, 0.60), loc="upper left",
               fontsize=8, title_fontsize=9, frameon=True)

    fig.suptitle(
        f"binary_pan_cancer — attention heatmap (Test set)\n"
        f"top {args.top_n} variable regions, sorted by CancerType → Stage",
        fontsize=12, y=0.99
    )

    out_path = os.path.join(out_dir, f"heatmap_attention_top{args.top_n}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")

    # 요약
    print("\nSamples per CancerType × Stage:")
    print(meta_sorted.groupby(["tumor_type", "stage"]).size().to_string())


if __name__ == "__main__":
    main()
