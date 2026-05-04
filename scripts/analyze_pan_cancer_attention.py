#!/usr/bin/env python3
"""
analyze_pan_cancer_attention.py

binary_pan_cancer 모델의 암종별 attention 패턴 분석.
각 암종에서 높은 attention을 받는 region이 다른지 확인.

Usage:
  python3 scripts/analyze_pan_cancer_attention.py --tag autosome
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)


def load_attention_per_sample(attn_dir, sample_list):
    """각 샘플의 attention weight 로드."""
    records = []
    for _, row in sample_list.iterrows():
        sid = row["sample_name"]
        fpath = os.path.join(attn_dir, f"{sid}_attention.npz")
        if not os.path.exists(fpath):
            continue
        d = np.load(fpath, allow_pickle=True)
        records.append({
            "sample_id": sid,
            "tumor_type": row["tumor_type"],
            "score": float(d["score"]),
            "attn": d["attn_weights"],
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="autosome")
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_score", type=float, default=0.5,
                        help="Cancer score threshold to include cancer samples")
    args = parser.parse_args()

    tag = args.tag
    task_name = f"binary_pan_cancer_{tag}" if tag else "binary_pan_cancer"
    attn_dir = os.path.join(PROJECT_ROOT, "results", task_name, "attention")

    if not os.path.exists(attn_dir):
        print(f"[ERROR] Attention dir not found: {attn_dir}")
        sys.exit(1)

    # 마커 정보
    marker_file = os.path.join(PROJECT_ROOT, "resource", "marker_ref_processed",
                               "cpgi_cancer_tissue_marker_hg38.marker.tsv")
    marker_df = pd.read_csv(marker_file, sep="\t")

    # 샘플 리스트 (Test split, cancer only)
    sample_file = os.path.join(PROJECT_ROOT, "resource", "marker_ref_processed",
                               "sample_list_cfDNA.tsv")
    sample_df = pd.read_csv(sample_file, sep="\t")
    cancer_samples = sample_df[
        (sample_df["Split_F"] == "Test") &
        (sample_df["tumor_type"] != "healthy")
    ].copy()

    print(f"Loading attention from: {attn_dir}")
    print(f"Cancer test samples: {len(cancer_samples)}")

    records = load_attention_per_sample(attn_dir, cancer_samples)
    print(f"Loaded: {len(records)} samples\n")

    if not records:
        print("[ERROR] No attention files found. Check if extraction completed.")
        sys.exit(1)

    cancer_types = ["colon", "gastric", "lung", "liver", "ovarian", "pancreas"]
    attn_by_type = {ct: [] for ct in cancer_types}
    for r in records:
        ct = r["tumor_type"]
        if ct in attn_by_type and r["score"] >= args.min_score:
            attn_by_type[ct].append(r["attn"])

    print("Samples used per cancer type (score >= %.2f):" % args.min_score)
    for ct in cancer_types:
        print(f"  {ct:<12}: {len(attn_by_type[ct])}")
    print()

    # 암종별 mean attention
    mean_attn = {}
    for ct in cancer_types:
        if attn_by_type[ct]:
            mean_attn[ct] = np.mean(np.stack(attn_by_type[ct]), axis=0)

    # attention vectors are sex-chr-filtered (5288), marker_df is full (5405)
    # use attention size as n_regions; build filtered marker_df to match
    drop_chr = {"chrX", "chrY", "chrMT"}
    marker_df_filtered = marker_df[~marker_df["chr"].isin(drop_chr)].reset_index(drop=True)
    n_regions = len(marker_df_filtered)  # 5288

    # ── 1. 암종별 Top-K regions ──────────────────────────────────────
    print("=" * 65)
    print(f"TOP-{args.top_k} ATTENTION REGIONS PER CANCER TYPE")
    print("=" * 65)
    for ct in cancer_types:
        if ct not in mean_attn:
            continue
        top_idx = np.argsort(mean_attn[ct])[::-1][:args.top_k]
        print(f"\n[{ct.upper()}]")
        print(f"  {'Rank':<5} {'Region':<25} {'Chr':<8} {'Category':<12} {'Mean Attn':>10}")
        print(f"  {'-'*65}")
        for rank, idx in enumerate(top_idx, 1):
            if idx < len(marker_df_filtered):
                row = marker_df_filtered.iloc[idx]
                region = f"{row.get('chr','?')}_{row.get('start','?')}"
                cat = str(row.get("label", "?"))
                chrom = str(row.get("chr", "?"))
            else:
                region, cat, chrom = "?", "?", "?"
            print(f"  {rank:<5} {region:<25} {chrom:<8} {cat:<12} {mean_attn[ct][idx]:>10.6f}")

    # ── 2. 암종 간 차별적 attention regions (Kruskal-Wallis) ─────────
    print("\n" + "=" * 65)
    print("DIFFERENTIAL ATTENTION REGIONS ACROSS CANCER TYPES (Kruskal-Wallis)")
    print("=" * 65)

    valid_types = [ct for ct in cancer_types if ct in mean_attn and len(attn_by_type[ct]) >= 3]
    groups = [np.stack(attn_by_type[ct]) for ct in valid_types]  # shape: (n_samples, n_regions)

    pvals = []
    stats = []
    for i in range(n_regions):
        region_data = [g[:, i] for g in groups]
        try:
            stat, p = kruskal(*region_data)
        except Exception:
            stat, p = 0.0, 1.0
        stats.append(stat)
        pvals.append(p)

    pvals = np.array(pvals)
    _, pvals_adj, _, _ = multipletests(pvals, method="fdr_bh")

    sig_idx = np.where(pvals_adj < 0.05)[0]
    print(f"\nSignificant regions (FDR < 0.05): {len(sig_idx)} / {n_regions}")

    if len(sig_idx) > 0:
        top_sig = sig_idx[np.argsort(pvals_adj[sig_idx])[:args.top_k]]
        print(f"\nTop-{args.top_k} differentially attended regions:")
        print(f"  {'Rank':<5} {'Region':<25} {'Category':<12} {'KW-stat':>8} {'FDR':>10}  {'Max in':<12}")
        print(f"  {'-'*75}")
        for rank, idx in enumerate(top_sig, 1):
            if idx < len(marker_df_filtered):
                row = marker_df_filtered.iloc[idx]
                region = f"{row.get('chr','?')}_{row.get('start','?')}"
                cat = str(row.get("label", "?"))
            else:
                region, cat = "?", "?"
            # which cancer type has highest attention for this region
            max_ct = valid_types[np.argmax([mean_attn[ct][idx] for ct in valid_types])]
            print(f"  {rank:<5} {region:<25} {cat:<12} {stats[idx]:>8.2f} {pvals_adj[idx]:>10.2e}  {max_ct:<12}")

    # ── 3. 암종 간 attention 유사도 매트릭스 ──────────────────────────
    print("\n" + "=" * 65)
    print("ATTENTION PATTERN SIMILARITY (Pearson r between cancer types)")
    print("=" * 65)
    header = "         " + "".join(f"{ct:>10}" for ct in valid_types)
    print(header)
    for ct1 in valid_types:
        row_str = f"{ct1:<9}"
        for ct2 in valid_types:
            r = np.corrcoef(mean_attn[ct1], mean_attn[ct2])[0, 1]
            row_str += f"{r:>10.4f}"
        print(row_str)

    # ── 4. 결과 저장 ──────────────────────────────────────────────────
    out_dir = os.path.join(PROJECT_ROOT, "results", task_name, "attention_per_cancer")
    os.makedirs(out_dir, exist_ok=True)

    # mean attention per cancer type
    mean_attn_df = pd.DataFrame(
        {ct: mean_attn[ct] for ct in valid_types},
        index=range(n_regions)
    )
    mean_attn_df.to_csv(os.path.join(out_dir, "mean_attention_per_cancer.tsv"), sep="\t")

    # differential regions
    diff_df = pd.DataFrame({
        "region_idx": range(n_regions),
        "kw_stat": stats,
        "pval": pvals,
        "fdr": pvals_adj,
    })
    diff_df = pd.concat([marker_df_filtered.reset_index(drop=True), diff_df], axis=1)
    diff_df_sig = diff_df[diff_df["fdr"] < 0.05].sort_values("fdr")
    diff_df_sig.to_csv(os.path.join(out_dir, "differential_attention_regions.tsv"),
                       sep="\t", index=False)

    print(f"\nSaved to: {out_dir}")
    print(f"  - mean_attention_per_cancer.tsv")
    print(f"  - differential_attention_regions.tsv ({len(diff_df_sig)} regions)")


if __name__ == "__main__":
    main()
