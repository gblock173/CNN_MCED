#!/usr/bin/env python3
"""
Step 1D/E: Tissue bedGraph에서 CpG island AMF 계산 및 차등 메틸화 분석

카테고리 D: Cancer vs Normal DM (각 암종 tumor vs 동일 암종 normal)
카테고리 E: Tissue of Origin (각 암종 tumor vs 다른 암종들 tumor)

통계 기준: AMF_diff > 0.1 AND t-test p-value < 0.01

출력:
  resource/marker_ref_processed/
    D_cancer_normal_stats.tsv       (모든 CpG islands × 암종 통계)
    D_cancer_normal_filtered.bed    (필터 통과한 islands)
    E_tissue_origin_stats.tsv
    E_tissue_origin_filtered.bed
  results/marker_set_stats/
    tissue_dm_volcano_{cancer}.png
    tissue_too_volcano_{cancer}.png
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import multiprocessing as mp
import pickle
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── 경로 설정 ────────────────────────────────────────────────────────────────
BASE    = Path('/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED')
REF_OUT = BASE / 'resource/marker_ref_processed'
RESULTS = BASE / 'results/marker_set_stats'
EXCEL   = BASE / 'data/15Cancer_sample_information_2603_ARPA_260407.xlsx'
CPGI    = Path('/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/resource/cpgi_marker_ref/cpgIslandExt_hg38_3col.bed')

RESULTS.mkdir(parents=True, exist_ok=True)

TARGET_CANCERS = ['colon', 'lung', 'liver', 'gastric', 'ovarian', 'pancreas']
N_CPUS = min(32, mp.cpu_count())

# ── CpG island 로드 ──────────────────────────────────────────────────────────
def load_islands(bed_path):
    """CpG islands를 numpy array로 로드 (빠른 탐색용)"""
    islands = []
    with open(bed_path) as f:
        for i, line in enumerate(f):
            parts = line.strip().split('\t')
            islands.append((parts[0], int(parts[1]), int(parts[2]), i))
    return islands  # [(chr, start, end, idx), ...]

def build_island_index(islands):
    """chr별로 정렬된 인덱스 구성 (binary search용)"""
    from collections import defaultdict
    idx = defaultdict(list)
    for chrom, start, end, i in islands:
        idx[chrom].append((start, end, i))
    for chrom in idx:
        idx[chrom].sort()
    return dict(idx)

# ── 단일 샘플 AMF 계산 (bedtools 방식) ─────────────────────────────────────
def compute_amf_for_sample(args):
    """
    bedtools intersect으로 bedGraph ∩ CpG islands, 각 island의 AMF 계산.
    반환: np.array shape (n_islands,) - AMF value, NaN if no coverage
    """
    bedgraph_path, cpgi_bed, n_islands = args
    import subprocess

    try:
        # bedGraph header 제외 후 bedtools intersect
        # bedGraph: chr start end pct meth_count unmeth_count (6 cols)
        # CpG islands: chr start end (3 cols, 3col BED)
        # intersect -wa -wb 출력: 9 cols
        #   $1-$3: island, $4-$9: bedGraph
        #   $8 = meth_count, $9 = unmeth_count
        cmd = (
            f"tail -n +2 {bedgraph_path} | "
            f"bedtools intersect -a {cpgi_bed} -b stdin -wa -wb | "
            f"awk 'OFS=\"\\t\" {{print $1, $2, $3, $8, $9}}'"
        )
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)

        if not result.stdout.strip():
            return {}, {}

        # 파싱: island_coord → (meth_sum, total_sum)
        from collections import defaultdict
        island_meth  = defaultdict(int)
        island_total = defaultdict(int)

        for line in result.stdout.strip().split('\n'):
            parts = line.split('\t')
            if len(parts) < 5:
                continue
            chrom, start, end = parts[0], parts[1], parts[2]
            key = (chrom, int(start), int(end))
            meth   = int(parts[3]) if parts[3] else 0
            unmeth = int(parts[4]) if parts[4] else 0
            island_meth[key]  += meth
            island_total[key] += meth + unmeth

        return island_meth, island_total

    except Exception as e:
        print(f"  Warning: {bedgraph_path}: {e}", file=sys.stderr)
        return {}, {}

# ── 샘플 정보 로드 ────────────────────────────────────────────────────────────
def load_sample_info(excel_path, target_cancers):
    print("샘플 정보 로드 중...")
    tumor_df  = pd.read_excel(excel_path, sheet_name='TumorTissue')
    normal_df = pd.read_excel(excel_path, sheet_name='NormalTissue')

    tumor_df  = tumor_df[tumor_df['tumor_type'].isin(target_cancers) &
                         tumor_df['bedgraph_exists'].fillna(False)].copy()
    normal_df = normal_df[normal_df['tumor_type'].isin(target_cancers) &
                          normal_df['bedgraph_exists'].fillna(False)].copy()

    print(f"  Tumor samples: {len(tumor_df)}")
    print(f"  Normal samples: {len(normal_df)}")
    for c in target_cancers:
        t = (tumor_df['tumor_type'] == c).sum()
        n = (normal_df['tumor_type'] == c).sum()
        print(f"    {c}: tumor={t}, normal={n}")

    return tumor_df, normal_df

# ── 병렬 AMF 계산 ────────────────────────────────────────────────────────────
def compute_all_amf(sample_df, islands, n_islands, cache_path, label=''):
    """모든 샘플의 AMF 행렬 계산 (캐시 지원)"""
    if cache_path.exists():
        print(f"  {label} AMF 캐시 로드: {cache_path}")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    print(f"  {label} AMF 계산 중 ({len(sample_df)} 샘플, {N_CPUS} 코어)...")

    # island 좌표 → 인덱스 매핑
    island_key_to_idx = {
        (chrom, start, end): idx
        for chrom, start, end, idx in islands
    }

    args_list = [
        (row['bedgraph_path_v3.0'], str(CPGI), n_islands)
        for _, row in sample_df.iterrows()
    ]

    amf_matrix = np.full((len(sample_df), n_islands), np.nan, dtype=np.float32)

    with mp.Pool(N_CPUS) as pool:
        for i, (island_meth, island_total) in enumerate(
            pool.imap(compute_amf_for_sample, args_list, chunksize=2)
        ):
            for key, total in island_total.items():
                if total > 0 and key in island_key_to_idx:
                    idx = island_key_to_idx[key]
                    amf_matrix[i, idx] = island_meth[key] / total
            if (i + 1) % 50 == 0:
                print(f"    {i+1}/{len(sample_df)} 완료", file=sys.stderr)

    with open(cache_path, 'wb') as f:
        pickle.dump(amf_matrix, f)
    print(f"  AMF 캐시 저장: {cache_path}")

    return amf_matrix

# ── Volcano Plot ─────────────────────────────────────────────────────────────
def plot_volcano(stats_df, amf_col, pval_col, title, out_path,
                 amf_thresh=0.1, p_thresh=0.01):
    fig, ax = plt.subplots(figsize=(8, 6))

    x = stats_df[amf_col].values
    y = -np.log10(stats_df[pval_col].clip(1e-300).values)

    sig = (np.abs(x) > amf_thresh) & (stats_df[pval_col].values < p_thresh)
    not_sig = ~sig

    ax.scatter(x[not_sig], y[not_sig], s=2, alpha=0.3, color='gray', label='Not significant')
    ax.scatter(x[sig],     y[sig],     s=4, alpha=0.7, color='red',  label=f'Significant (n={sig.sum()})')

    ax.axvline(x= amf_thresh, color='blue',  linestyle='--', linewidth=0.8, alpha=0.7)
    ax.axvline(x=-amf_thresh, color='blue',  linestyle='--', linewidth=0.8, alpha=0.7)
    ax.axhline(y=-np.log10(p_thresh), color='orange', linestyle='--', linewidth=0.8, alpha=0.7)

    ax.set_xlabel('AMF difference (tumor - normal)', fontsize=12)
    ax.set_ylabel('-log10(p-value)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Volcano plot: {out_path}")

# ── 카테고리 D: Cancer vs Normal DM ─────────────────────────────────────────
def compute_category_D(tumor_amf, normal_amf, tumor_df, normal_df, islands, target_cancers):
    """각 암종별 tumor vs normal differential methylation"""
    print("\n=== 카테고리 D: Cancer vs Normal DM ===")

    all_stats = []
    filtered_islands = set()

    for cancer in target_cancers:
        tumor_idx  = (tumor_df['tumor_type'] == cancer).values
        normal_idx = (normal_df['tumor_type'] == cancer).values

        t_amf = tumor_amf[tumor_idx]   # (n_tumor, n_islands)
        n_amf = normal_amf[normal_idx]  # (n_normal, n_islands)

        n_tumor  = t_amf.shape[0]
        n_normal = n_amf.shape[0]

        if n_tumor < 2 or n_normal < 2:
            print(f"  {cancer}: 샘플 부족 (tumor={n_tumor}, normal={n_normal}), skip")
            continue

        print(f"  {cancer}: tumor={n_tumor}, normal={n_normal}")

        # 각 island별 통계
        mean_tumor  = np.nanmean(t_amf, axis=0)
        mean_normal = np.nanmean(n_amf, axis=0)
        amf_diff    = mean_tumor - mean_normal

        pvals = np.ones(len(islands))
        for i in range(len(islands)):
            t_vals = t_amf[:, i][~np.isnan(t_amf[:, i])]
            n_vals = n_amf[:, i][~np.isnan(n_amf[:, i])]
            if len(t_vals) >= 3 and len(n_vals) >= 3:
                try:
                    _, p = stats.ttest_ind(t_vals, n_vals)
                    pvals[i] = p if not np.isnan(p) else 1.0
                except:
                    pass

        # 결과 수집
        for i, (chrom, start, end, idx) in enumerate(islands):
            all_stats.append({
                'island_idx': idx,
                'chr': chrom, 'start': start, 'end': end,
                'cancer': cancer,
                'mean_tumor_amf': mean_tumor[i],
                'mean_normal_amf': mean_normal[i],
                'amf_diff': amf_diff[i],
                'pvalue': pvals[i],
                'n_tumor': n_tumor,
                'n_normal': n_normal
            })

        # 필터링
        sig = (np.abs(amf_diff) > 0.1) & (pvals < 0.01)
        sig_count = sig.sum()
        for i in np.where(sig)[0]:
            filtered_islands.add(islands[i][3])  # island idx
        print(f"    유의한 DM islands: {sig_count}")

        # Volcano plot
        tmp_df = pd.DataFrame({
            'amf_diff': amf_diff,
            'pvalue': pvals
        })
        plot_volcano(
            tmp_df, 'amf_diff', 'pvalue',
            f'Category D: {cancer} Tumor vs Normal',
            RESULTS / f'D_tissue_dm_volcano_{cancer}.png'
        )

    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(REF_OUT / 'D_cancer_normal_stats.tsv', sep='\t', index=False)
    print(f"\n  카테고리 D 통계 저장: D_cancer_normal_stats.tsv ({len(stats_df)} rows)")
    print(f"  필터 통과 unique islands: {len(filtered_islands)}")

    # filtered islands BED 저장
    with open(REF_OUT / 'D_cancer_normal_filtered.bed', 'w') as f:
        for chrom, start, end, idx in islands:
            if idx in filtered_islands:
                f.write(f"{chrom}\t{start}\t{end}\t{idx}\n")

    return filtered_islands

# ── 카테고리 E: Tissue of Origin ─────────────────────────────────────────────
def compute_category_E(tumor_amf, tumor_df, islands, target_cancers):
    """각 암종 tumor vs 나머지 암종들 tumor (tissue of origin markers)"""
    print("\n=== 카테고리 E: Tissue of Origin ===")

    all_stats = []
    filtered_islands = set()

    for cancer in target_cancers:
        target_idx = (tumor_df['tumor_type'] == cancer).values
        other_idx  = (tumor_df['tumor_type'] != cancer).values

        t_amf = tumor_amf[target_idx]  # (n_target, n_islands)
        o_amf = tumor_amf[other_idx]   # (n_other, n_islands)

        n_target = t_amf.shape[0]
        n_other  = o_amf.shape[0]

        print(f"  {cancer}: {n_target} vs others {n_other}")

        mean_target = np.nanmean(t_amf, axis=0)
        mean_other  = np.nanmean(o_amf, axis=0)
        amf_diff    = mean_target - mean_other

        pvals = np.ones(len(islands))
        for i in range(len(islands)):
            t_vals = t_amf[:, i][~np.isnan(t_amf[:, i])]
            o_vals = o_amf[:, i][~np.isnan(o_amf[:, i])]
            if len(t_vals) >= 3 and len(o_vals) >= 3:
                try:
                    _, p = stats.ttest_ind(t_vals, o_vals)
                    pvals[i] = p if not np.isnan(p) else 1.0
                except:
                    pass

        for i, (chrom, start, end, idx) in enumerate(islands):
            all_stats.append({
                'island_idx': idx,
                'chr': chrom, 'start': start, 'end': end,
                'cancer': cancer,
                'mean_target_amf': mean_target[i],
                'mean_other_amf': mean_other[i],
                'amf_diff': amf_diff[i],
                'pvalue': pvals[i],
                'n_target': n_target,
                'n_other': n_other
            })

        sig = (np.abs(amf_diff) > 0.1) & (pvals < 0.01)
        sig_count = sig.sum()
        for i in np.where(sig)[0]:
            filtered_islands.add(islands[i][3])
        print(f"    유의한 TOO islands: {sig_count}")

        tmp_df = pd.DataFrame({'amf_diff': amf_diff, 'pvalue': pvals})
        plot_volcano(
            tmp_df, 'amf_diff', 'pvalue',
            f'Category E: {cancer} vs Other Tumors',
            RESULTS / f'E_tissue_too_volcano_{cancer}.png'
        )

    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(REF_OUT / 'E_tissue_origin_stats.tsv', sep='\t', index=False)
    print(f"\n  카테고리 E 통계 저장: E_tissue_origin_stats.tsv ({len(stats_df)} rows)")
    print(f"  필터 통과 unique islands: {len(filtered_islands)}")

    with open(REF_OUT / 'E_tissue_origin_filtered.bed', 'w') as f:
        for chrom, start, end, idx in islands:
            if idx in filtered_islands:
                f.write(f"{chrom}\t{start}\t{end}\t{idx}\n")

    return filtered_islands

# ── 메인 ────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Step 1D/E: Tissue AMF 계산 및 차등 메틸화 분석 ===\n")

    # CpG islands 로드
    print("CpG islands 로드 중...")
    islands = load_islands(CPGI)
    n_islands = len(islands)
    print(f"  {n_islands} CpG islands 로드 완료")

    # 샘플 정보 로드
    tumor_df, normal_df = load_sample_info(EXCEL, TARGET_CANCERS)

    # AMF 행렬 계산 (캐시 지원 - 재실행 시 빠름)
    tumor_cache  = REF_OUT / 'amf_tumor_matrix.pkl'
    normal_cache = REF_OUT / 'amf_normal_matrix.pkl'

    tumor_amf  = compute_all_amf(tumor_df,  islands, n_islands, tumor_cache,  'Tumor')
    normal_amf = compute_all_amf(normal_df, islands, n_islands, normal_cache, 'Normal')

    print(f"\nAMF 행렬 크기:")
    print(f"  Tumor:  {tumor_amf.shape}  (samples × islands)")
    print(f"  Normal: {normal_amf.shape} (samples × islands)")

    # 카테고리 D: Cancer vs Normal
    D_islands = compute_category_D(tumor_amf, normal_amf, tumor_df, normal_df, islands, TARGET_CANCERS)

    # 카테고리 E: Tissue of Origin
    E_islands = compute_category_E(tumor_amf, tumor_df, islands, TARGET_CANCERS)

    # 최종 요약
    print("\n=== 카테고리 D/E 요약 ===")
    print(f"  D (Cancer vs Normal DM):    {len(D_islands):6d} unique islands")
    print(f"  E (Tissue of Origin):       {len(E_islands):6d} unique islands")
    print(f"  D ∪ E:                      {len(D_islands | E_islands):6d} unique islands")
    print(f"\n  다음 단계: build_marker_set_step2_merge.py (최종 마커셋 통합)")
