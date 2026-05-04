#!/usr/bin/env python3
"""
Step 1.5: 방향성 기반 마커 필터링 + 3가지 유의성 검정

POOR/RISKY 마커 제외 후, 유지할 9개 패턴의 islands에 대해:
  (a) Tumor vs Normal (암종별)
  (b) Tumor vs Healthy cfDNA (암종별)
  (c) Tissue of Origin (암종별 one-vs-rest)
"""

import pickle
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── 경로 설정 ────────────────────────────────────────────────────────────────
BASE = Path('/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED')
REF_OUT = BASE / 'resource' / 'marker_ref_processed'
RESULTS = BASE / 'results' / 'marker_set_stats'
EXCEL   = BASE / 'data' / '15Cancer_sample_information_2603_ARPA_260407.xlsx'
CPGI_BED = Path('/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/resource/cpgi_marker_ref/cpgIslandExt_hg38_3col.bed')

TARGET_CANCERS = ['colon', 'lung', 'liver', 'gastric', 'ovarian', 'pancreas']

RESULTS.mkdir(parents=True, exist_ok=True)

# ── 1. 데이터 로드 ───────────────────────────────────────────────────────────
print("=== Step 1.5: 방향성 기반 마커 필터링 + 유의성 검정 ===\n")

print("데이터 로드 중...")
with open(REF_OUT / 'amf_tumor_matrix.pkl', 'rb') as f:
    tumor_amf = pickle.load(f)
with open(REF_OUT / 'amf_normal_matrix.pkl', 'rb') as f:
    normal_amf = pickle.load(f)
with open(REF_OUT / 'amf_healthy_train_676_matrix.pkl', 'rb') as f:
    healthy_amf = pickle.load(f)

print(f"  Tumor: {tumor_amf.shape}, Normal: {normal_amf.shape}, Healthy: {healthy_amf.shape}")

# CpG island 좌표
cpgi_all = []
with open(CPGI_BED) as f:
    for line in f:
        p = line.strip().split('\t')
        cpgi_all.append((p[0], int(p[1]), int(p[2])))
n_islands = len(cpgi_all)
print(f"  CpG islands: {n_islands}")

# 샘플 정보
tumor_df  = pd.read_excel(EXCEL, sheet_name='TumorTissue')
normal_df = pd.read_excel(EXCEL, sheet_name='NormalTissue')
tumor_df  = tumor_df[tumor_df['tumor_type'].isin(TARGET_CANCERS) &
                     tumor_df['bedgraph_exists'].fillna(False)].copy()
normal_df = normal_df[normal_df['tumor_type'].isin(TARGET_CANCERS) &
                      normal_df['bedgraph_exists'].fillna(False)].copy()

print(f"  Tumor samples: {len(tumor_df)}, Normal samples: {len(normal_df)}")
for c in TARGET_CANCERS:
    t = (tumor_df['tumor_type'] == c).sum()
    n = (normal_df['tumor_type'] == c).sum()
    print(f"    {c}: tumor={t}, normal={n}")

# ── 2. 방향성 필터링 ────────────────────────────────────────────────────────
print("\n방향성 필터링 중...")

n_med = np.nanmedian(normal_amf, axis=0)
t_med = np.nanmedian(tumor_amf, axis=0)
h_med = np.nanmedian(healthy_amf, axis=0)

valid = ~(np.isnan(n_med) | np.isnan(t_med) | np.isnan(h_med))

# AMF type
h_low  = (h_med < 0.2) & valid
h_mid  = (h_med >= 0.2) & (h_med <= 0.7) & valid
h_high = (h_med > 0.7) & valid

# Direction patterns
p_TNH = (t_med > n_med) & (n_med > h_med)  # T > N > H
p_THN = (t_med > h_med) & (h_med > n_med)  # T > H > N
p_NTH = (n_med > t_med) & (t_med > h_med)  # N > T > H
p_HTN = (h_med > t_med) & (t_med > n_med)  # H > T > N
p_NHT = (n_med > h_med) & (h_med > t_med)  # N > H > T
p_HNT = (h_med > n_med) & (n_med > t_med)  # H > N > T

# 유지할 9개 패턴
keep_mask = (
    (h_low  & p_TNH) |  # Low  T>N>H  ⭐ BEST
    (h_low  & p_HNT) |  # Low  H>N>T  △ WEAK
    (h_mid  & p_TNH) |  # Mid  T>N>H  ⭐ BEST
    (h_mid  & p_THN) |  # Mid  T>H>N  ○ OK
    (h_mid  & p_NTH) |  # Mid  N>T>H  △ 주의
    (h_mid  & p_HTN) |  # Mid  H>T>N  △ 주의
    (h_mid  & p_HNT) |  # Mid  H>N>T  ○ GOOD
    (h_high & p_TNH) |  # High T>N>H  ○ OK
    (h_high & p_HNT)    # High H>N>T  ○ OK
)

kept_indices = np.where(keep_mask)[0]
print(f"  유지할 islands: {len(kept_indices)} / {n_islands} (valid: {valid.sum()})")

# 각 island의 AMF type과 direction 라벨
amf_type_arr = np.full(n_islands, '', dtype=object)
amf_type_arr[h_low]  = 'Low (<0.2)'
amf_type_arr[h_mid]  = 'Mid (0.2-0.7)'
amf_type_arr[h_high] = 'High (>0.7)'

direction_arr = np.full(n_islands, '', dtype=object)
direction_arr[p_TNH] = 'T>N>H'
direction_arr[p_THN] = 'T>H>N'
direction_arr[p_NTH] = 'N>T>H'
direction_arr[p_HTN] = 'H>T>N'
direction_arr[p_NHT] = 'N>H>T'
direction_arr[p_HNT] = 'H>N>T'

# 저장
np.save(REF_OUT / 'filtered_island_indices.npy', kept_indices)
print(f"  저장: filtered_island_indices.npy ({len(kept_indices)} islands)")

# 패턴별 개수 요약
for amf_label in ['Low (<0.2)', 'Mid (0.2-0.7)', 'High (>0.7)']:
    for dir_label in ['T>N>H', 'T>H>N', 'N>T>H', 'H>T>N', 'N>H>T', 'H>N>T']:
        mask = (amf_type_arr == amf_label) & (direction_arr == dir_label) & keep_mask
        if mask.sum() > 0:
            print(f"    {amf_label:14s} {dir_label:6s}: {mask.sum()}")

# ── 3. 통계 계산 함수 ───────────────────────────────────────────────────────
def compute_ttest_vectorized(group1_amf, group2_amf, island_indices):
    """Vectorized t-test for filtered islands"""
    n1 = group1_amf.shape[0]
    n2 = group2_amf.shape[0]

    mean1 = np.nanmean(group1_amf[:, island_indices], axis=0)
    mean2 = np.nanmean(group2_amf[:, island_indices], axis=0)
    diff = mean1 - mean2

    pvals = np.ones(len(island_indices))
    for j, idx in enumerate(island_indices):
        v1 = group1_amf[:, idx]
        v2 = group2_amf[:, idx]
        v1 = v1[~np.isnan(v1)]
        v2 = v2[~np.isnan(v2)]
        if len(v1) >= 3 and len(v2) >= 3:
            try:
                _, p = stats.ttest_ind(v1, v2)
                pvals[j] = p if not np.isnan(p) else 1.0
            except:
                pass

    return mean1, mean2, diff, pvals


def plot_volcano(amf_diff, pvals, title, out_path, amf_thresh=0.20, p_thresh=0.01):
    fig, ax = plt.subplots(figsize=(8, 6))
    x = amf_diff
    y = -np.log10(np.clip(pvals, 1e-300, None))
    sig = (np.abs(x) > amf_thresh) & (pvals < p_thresh)

    ax.scatter(x[~sig], y[~sig], s=2, alpha=0.3, color='gray', label='Not significant')
    ax.scatter(x[sig],  y[sig],  s=4, alpha=0.7, color='red',  label=f'Significant (n={sig.sum()})')
    ax.axvline(x= amf_thresh, color='blue',  ls='--', lw=0.8, alpha=0.7)
    ax.axvline(x=-amf_thresh, color='blue',  ls='--', lw=0.8, alpha=0.7)
    ax.axhline(y=-np.log10(p_thresh), color='orange', ls='--', lw=0.8, alpha=0.7)
    ax.set_xlabel('AMF difference', fontsize=12)
    ax.set_ylabel('-log10(p-value)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ── 4. (a) Tumor vs Normal ──────────────────────────────────────────────────
print("\n=== (a) Tumor vs Normal (암종별) ===")

all_D = []
for cancer in TARGET_CANCERS:
    t_idx = np.where(tumor_df['tumor_type'] == cancer)[0]
    n_idx = np.where(normal_df['tumor_type'] == cancer)[0]

    if len(t_idx) < 2 or len(n_idx) < 2:
        print(f"  {cancer}: skip (tumor={len(t_idx)}, normal={len(n_idx)})")
        continue

    t_amf = tumor_amf[t_idx]
    n_amf = normal_amf[n_idx]

    mean_t, mean_n, diff, pvals = compute_ttest_vectorized(t_amf, n_amf, kept_indices)

    sig = (np.abs(diff) > 0.20) & (pvals < 0.01)
    print(f"  {cancer}: tumor={len(t_idx)}, normal={len(n_idx)}, sig={sig.sum()}")

    for j, idx in enumerate(kept_indices):
        chrom, start, end = cpgi_all[idx]
        all_D.append({
            'island_idx': idx, 'chr': chrom, 'start': start, 'end': end,
            'h_amf_type': amf_type_arr[idx], 'direction': direction_arr[idx],
            'cancer': cancer,
            'mean_tumor_amf': mean_t[j], 'mean_normal_amf': mean_n[j],
            'amf_diff': diff[j], 'pvalue': pvals[j],
            'n_tumor': len(t_idx), 'n_normal': len(n_idx)
        })

    plot_volcano(diff, pvals,
                 f'Filtered D: {cancer} Tumor vs Normal (n={sig.sum()} sig)',
                 RESULTS / f'filtered_volcano_D_{cancer}.png')

df_D = pd.DataFrame(all_D)
df_D.to_csv(REF_OUT / 'filtered_D_tumor_vs_normal.tsv', sep='\t', index=False)
print(f"  저장: filtered_D_tumor_vs_normal.tsv ({len(df_D)} rows)")

# ── 5. (b) Tumor vs Healthy cfDNA ───────────────────────────────────────────
print("\n=== (b) Tumor vs Healthy cfDNA (암종별) ===")

all_TH = []
for cancer in TARGET_CANCERS:
    t_idx = np.where(tumor_df['tumor_type'] == cancer)[0]
    t_amf = tumor_amf[t_idx]

    mean_t, mean_h, diff, pvals = compute_ttest_vectorized(t_amf, healthy_amf, kept_indices)

    sig = (np.abs(diff) > 0.20) & (pvals < 0.01)
    print(f"  {cancer}: tumor={len(t_idx)}, healthy={healthy_amf.shape[0]}, sig={sig.sum()}")

    for j, idx in enumerate(kept_indices):
        chrom, start, end = cpgi_all[idx]
        all_TH.append({
            'island_idx': idx, 'chr': chrom, 'start': start, 'end': end,
            'h_amf_type': amf_type_arr[idx], 'direction': direction_arr[idx],
            'cancer': cancer,
            'mean_tumor_amf': mean_t[j], 'mean_healthy_amf': mean_h[j],
            'amf_diff': diff[j], 'pvalue': pvals[j],
            'n_tumor': len(t_idx), 'n_healthy': healthy_amf.shape[0]
        })

    plot_volcano(diff, pvals,
                 f'Filtered TH: {cancer} Tumor vs Healthy (n={sig.sum()} sig)',
                 RESULTS / f'filtered_volcano_TH_{cancer}.png')

df_TH = pd.DataFrame(all_TH)
df_TH.to_csv(REF_OUT / 'filtered_TH_tumor_vs_healthy.tsv', sep='\t', index=False)
print(f"  저장: filtered_TH_tumor_vs_healthy.tsv ({len(df_TH)} rows)")

# ── 6. (c) Tissue of Origin ─────────────────────────────────────────────────
print("\n=== (c) Tissue of Origin (암종별 one-vs-rest) ===")

all_E = []
for cancer in TARGET_CANCERS:
    target_idx = np.where(tumor_df['tumor_type'] == cancer)[0]
    other_idx  = np.where(tumor_df['tumor_type'] != cancer)[0]

    tgt_amf = tumor_amf[target_idx]
    oth_amf = tumor_amf[other_idx]

    mean_tgt, mean_oth, diff, pvals = compute_ttest_vectorized(tgt_amf, oth_amf, kept_indices)

    sig = (np.abs(diff) > 0.20) & (pvals < 0.01)
    print(f"  {cancer}: target={len(target_idx)}, others={len(other_idx)}, sig={sig.sum()}")

    for j, idx in enumerate(kept_indices):
        chrom, start, end = cpgi_all[idx]
        all_E.append({
            'island_idx': idx, 'chr': chrom, 'start': start, 'end': end,
            'h_amf_type': amf_type_arr[idx], 'direction': direction_arr[idx],
            'cancer': cancer,
            'mean_target_amf': mean_tgt[j], 'mean_other_amf': mean_oth[j],
            'amf_diff': diff[j], 'pvalue': pvals[j],
            'n_target': len(target_idx), 'n_other': len(other_idx)
        })

    plot_volcano(diff, pvals,
                 f'Filtered E: {cancer} vs Others (n={sig.sum()} sig)',
                 RESULTS / f'filtered_volcano_E_{cancer}.png')

df_E = pd.DataFrame(all_E)
df_E.to_csv(REF_OUT / 'filtered_E_tissue_of_origin.tsv', sep='\t', index=False)
print(f"  저장: filtered_E_tissue_of_origin.tsv ({len(df_E)} rows)")

# ── 7. 요약 ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("=== 요약 ===\n")
print(f"필터된 islands: {len(kept_indices)}")
print()

for name, df, diff_col in [
    ('(a) Tumor vs Normal', df_D, 'amf_diff'),
    ('(b) Tumor vs Healthy', df_TH, 'amf_diff'),
    ('(c) Tissue of Origin', df_E, 'amf_diff'),
]:
    print(f"{name}:")
    for cancer in TARGET_CANCERS:
        sub = df[df['cancer'] == cancer]
        for thr in [0.10, 0.15, 0.20, 0.30]:
            sig = (sub[diff_col].abs() > thr) & (sub['pvalue'] < 0.01)
            n_sig = sig.sum()
            print(f"  {cancer:10s} |diff|>{thr:.2f} & p<0.01: {n_sig:>5}")
        print()
    print()

print("완료!")
