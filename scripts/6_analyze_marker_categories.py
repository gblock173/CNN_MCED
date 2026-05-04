#!/usr/bin/env python3
"""
6_analyze_marker_categories.py — Marker 카테고리별 Attention 분석

Stage 3(3_extract_attention.py) 완료 후 실행.

Purpose:
  1. B/C/TH/E 카테고리별 평균 attention weight 분석
     → 어떤 카테고리가 MIL에서 중요한지 검증
  2. Task별(binary_colon, binary_gastric, ..., multiclass) 비교
  3. Gene-level 집계 (같은 gene의 여러 region → gene별 attention)
  4. Known marker overlap (Vogelstein, Roadmap) 검증

Expected result:
  - Task 1 (Binary): TH 카테고리 높음 (cfDNA 분류력 직접 반영)
  - Task 2 (Multiclass): E 카테고리 높음 (tissue of origin 구분)

Output:
  results/marker_analysis/
    category_attention_{task}.png     — 카테고리별 violin plot
    top_genes_{task}.tsv              — Top gene by attention
    category_summary.tsv              — task × category matrix
    overlap_with_known_markers.tsv    — Vogelstein 등과의 overlap

Usage:
  python3 6_analyze_marker_categories.py --task all
  python3 6_analyze_marker_categories.py --task binary_colon --top_n 30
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from utils import load_config, load_marker_info

CANCER_TYPES = ["colon", "gastric", "lung", "liver", "ovarian", "pancreas"]
ALL_TASKS = [f"binary_{c}" for c in CANCER_TYPES] + ["multiclass"]
CATEGORIES = ["in_B", "in_C", "in_TH", "in_E"]
CATEGORY_LABELS = {
    "in_B": "B (Vogelstein)",
    "in_C": "C (Roadmap H3K4me3)",
    "in_TH": "TH (Tumor vs Healthy)",
    "in_E": "E (Tissue of Origin)",
}


def analyze_task(task_name, cfg, top_n=30):
    """하나의 task에 대해 카테고리별/유전자별 분석."""
    print(f"\n{'='*60}")
    print(f"  Task: {task_name}")
    print(f"{'='*60}")

    # mean_attention.npz 로드 (3_extract_attention.py 결과)
    attn_dir = os.path.join(cfg["results_dir"], task_name, "attention")
    mean_attn_path = os.path.join(attn_dir, "mean_attention.npz")
    if not os.path.exists(mean_attn_path):
        print(f"  ❌ {mean_attn_path} not found. Skip.")
        return None

    npz = np.load(mean_attn_path)
    mean_attn = npz["mean_attn"]  # (5405,)
    region_names = npz["region_names"]

    # 마커 정보 merge
    marker_df = load_marker_info(cfg["marker_file"])
    df = marker_df.copy()
    df["mean_attn"] = mean_attn
    df["rank"] = df["mean_attn"].rank(ascending=False, method="min").astype(int)

    # --- 1. Category-level 집계 ---
    cat_stats = {}
    total_attn_sum = mean_attn.sum()
    for cat in CATEGORIES:
        in_cat = df[df[cat] == True]
        cat_stats[cat] = {
            "n_regions": len(in_cat),
            "mean_attn": in_cat["mean_attn"].mean(),
            "median_attn": in_cat["mean_attn"].median(),
            "sum_attn": in_cat["mean_attn"].sum(),
            "attn_fraction": in_cat["mean_attn"].sum() / total_attn_sum,
            "top10_count": ((in_cat["rank"] <= 10)).sum(),
            "top100_count": ((in_cat["rank"] <= 100)).sum(),
        }

    print(f"\n  📊 Category-level attention:")
    print(f"  {'Cat':12s} {'N':>6s} {'mean':>10s} {'attn%':>8s} {'top10':>6s} {'top100':>7s}")
    for cat in CATEGORIES:
        s = cat_stats[cat]
        print(f"  {CATEGORY_LABELS[cat]:25s} {s['n_regions']:>6d} "
              f"{s['mean_attn']:>10.6f} {s['attn_fraction']*100:>7.2f}% "
              f"{s['top10_count']:>6d} {s['top100_count']:>7d}")

    # --- 2. Violin plot ---
    out_dir = os.path.join(cfg["results_dir"], "marker_analysis")
    os.makedirs(out_dir, exist_ok=True)

    plot_data = []
    for cat in CATEGORIES:
        for val in df[df[cat] == True]["mean_attn"]:
            plot_data.append({"Category": CATEGORY_LABELS[cat], "Attention": val})
    plot_df = pd.DataFrame(plot_data)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.violinplot(data=plot_df, x="Category", y="Attention", ax=ax,
                   inner="box", cut=0)
    ax.set_yscale("log")
    ax.set_title(f"Attention distribution by marker category — {task_name}")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"category_attention_{task_name}.png"), dpi=150)
    plt.close()

    # --- 3. Gene-level 집계 ---
    gene_df = df[df["Gene"].notna() & (df["Gene"] != "NA")].copy()
    if len(gene_df) > 0:
        gene_agg = gene_df.groupby("Gene").agg(
            n_regions=("reg", "count"),
            mean_attn=("mean_attn", "mean"),
            max_attn=("mean_attn", "max"),
            sum_attn=("mean_attn", "sum"),
        ).reset_index().sort_values("sum_attn", ascending=False)

        gene_agg_path = os.path.join(out_dir, f"top_genes_{task_name}.tsv")
        gene_agg.head(top_n * 2).to_csv(gene_agg_path, sep="\t", index=False)

        print(f"\n  🧬 Top {min(top_n, len(gene_agg))} genes by sum_attention:")
        for i in range(min(top_n, len(gene_agg))):
            g = gene_agg.iloc[i]
            print(f"    {i+1:3d}. {g['Gene']:15s} "
                  f"n={g['n_regions']:2d} sum={g['sum_attn']:.5f} "
                  f"max={g['max_attn']:.5f}")

    # --- 4. Top region detailed ---
    top_regions = df.nlargest(top_n, "mean_attn")
    top_path = os.path.join(out_dir, f"top_regions_{task_name}.tsv")
    top_cols = ["rank", "reg", "chr", "Gene", "label", "mean_attn",
                "in_B", "in_C", "in_TH", "in_E"]
    top_regions[top_cols].to_csv(top_path, sep="\t", index=False)

    return cat_stats


def plot_summary_heatmap(all_results, cfg):
    """Task × Category heatmap."""
    tasks = list(all_results.keys())
    data = np.zeros((len(tasks), len(CATEGORIES)))
    for i, task in enumerate(tasks):
        for j, cat in enumerate(CATEGORIES):
            data[i, j] = all_results[task][cat]["attn_fraction"]

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(data, annot=True, fmt=".3f", cmap="viridis",
                xticklabels=[CATEGORY_LABELS[c] for c in CATEGORIES],
                yticklabels=tasks, ax=ax)
    ax.set_title("Attention fraction by task × category")
    plt.xticks(rotation=20)
    plt.tight_layout()

    out_path = os.path.join(cfg["results_dir"], "marker_analysis",
                             "summary_heatmap.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\n  Summary heatmap: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="all")
    parser.add_argument("--top_n", type=int, default=30)
    parser.add_argument("--project_root", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.project_root)

    if args.task == "all":
        tasks = ALL_TASKS
    else:
        tasks = [args.task]

    all_results = {}
    summary_rows = []
    for task in tasks:
        cat_stats = analyze_task(task, cfg, top_n=args.top_n)
        if cat_stats is not None:
            all_results[task] = cat_stats
            for cat in CATEGORIES:
                summary_rows.append({
                    "task": task,
                    "category": cat,
                    "label": CATEGORY_LABELS[cat],
                    **cat_stats[cat],
                })

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        out_dir = os.path.join(cfg["results_dir"], "marker_analysis")
        os.makedirs(out_dir, exist_ok=True)
        summary_path = os.path.join(out_dir, "category_summary.tsv")
        summary_df.to_csv(summary_path, sep="\t", index=False)
        print(f"\n  Summary: {summary_path}")

    if len(all_results) > 1:
        plot_summary_heatmap(all_results, cfg)

    print("\n✅ Marker category analysis complete!")


if __name__ == "__main__":
    main()
