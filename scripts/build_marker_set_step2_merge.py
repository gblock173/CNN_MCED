#!/usr/bin/env python3
"""
Step 2: 카테고리 B/C/TH/E 통합 → 최종 마커셋 생성

전략: (B ∪ TH_selected ∪ E) OR C
  - TH 마커 선택: TH∩E 전부 포함 + TH-only 중 암종별 top-K (score 랭킹)
  - score = |diff| × -log10(p) → 효과 크기 × 통계적 신뢰도
  - K=300: 암종별 균등 300개, pancreas도 확보

결정사항 (2026-04-10):
  - D (Tumor vs Normal tissue) 제외: cfDNA dilution으로 분류력 없음
  - |diff| threshold: 0.20, TH 추가 필터링으로 5,320 → ~2,500 축소

각 island를 1kb window로 정규화
최종 포맷: CRC.251231.marker.tsv와 호환

출력:
  resource/marker_ref_processed/
    cpgi_cancer_tissue_marker_hg38.marker.tsv (최종 마커셋)
    marker_set_summary.txt (통계)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── 경로 ────────────────────────────────────────────────────────────────────
BASE = Path('/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED')
OUT = BASE / 'resource/marker_ref_processed'

CPGI     = Path('/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/resource/cpgi_marker_ref/cpgIslandExt_hg38.bed')
B_BED    = OUT / 'B_vogelstein_cpgi.bed'
C_BED    = OUT / 'C_roadmap_cpgi.bed'
TH_TSV   = OUT / 'filtered_TH_tumor_vs_healthy.tsv'   # Tumor vs Healthy cfDNA (D 대체)
E_TSV    = OUT / 'filtered_E_tissue_of_origin.tsv'

# ── 1. 각 카테고리 로드 ──────────────────────────────────────────────────────
print("=== Step 2: 최종 마커셋 통합 ===\n")

print("카테고리 로드 중...")

# A: 모든 CpG islands (reference) — 좌표→index 매핑
cpgi_coords = []   # idx → (chr, start, end)
coord_to_idx = {}  # (chr, start, end) → idx
with open(CPGI) as f:
    for i, line in enumerate(f):
        parts = line.strip().split('\t')
        key = (parts[0], int(parts[1]), int(parts[2]))
        cpgi_coords.append(key)
        coord_to_idx[key] = i

print(f"  A (all CpG islands): {len(cpgi_coords)}")

# B: Vogelstein — 좌표 BED → integer index로 변환
b_set = set()
b_genes = {}  # idx → gene_name
if B_BED.exists():
    with open(B_BED) as f:
        for line in f:
            parts = line.strip().split('\t')
            key = (parts[0], int(parts[1]), int(parts[2]))
            if key in coord_to_idx:
                idx = coord_to_idx[key]
                b_set.add(idx)
                if len(parts) >= 5:
                    b_genes[idx] = parts[4]
print(f"  B (Vogelstein): {len(b_set)}")

# C: Roadmap H3K4me3 — 좌표 BED → integer index로 변환
c_set = set()
if C_BED.exists():
    with open(C_BED) as f:
        for line in f:
            parts = line.strip().split('\t')
            key = (parts[0], int(parts[1]), int(parts[2]))
            if key in coord_to_idx:
                c_set.add(coord_to_idx[key])
print(f"  C (Roadmap H3K4me3): {len(c_set)}")

# TH: Tumor vs Healthy cfDNA (|diff|>0.20 & p<0.01) — 전체 유의 마커
th_df = pd.read_csv(TH_TSV, sep='\t')
th_sig = th_df[(th_df['amf_diff'].abs() > 0.20) & (th_df['pvalue'] < 0.01)].copy()
th_all = set(th_sig['island_idx'].unique())
print(f"  TH (Tumor vs Healthy, all sig): {len(th_all)}")

# E: Tissue of Origin (|diff|>0.20 & p<0.01)
e_df = pd.read_csv(E_TSV, sep='\t')
e_set = set(e_df[(e_df['amf_diff'].abs() > 0.20) & (e_df['pvalue'] < 0.01)]['island_idx'].unique())
print(f"  E (Tissue of Origin): {len(e_set)}")

# ── 2. TH 마커 선택: TH∩E 전부 + TH-only top-K per cancer ────────────────
print("\n=== TH 마커 선택 (hybrid) ===")

TARGET_CANCERS = ['colon', 'lung', 'liver', 'gastric', 'ovarian', 'pancreas']
TOP_K = 300

th_and_e = th_all & e_set
th_only  = th_all - e_set
print(f"  TH∩E (전부 포함): {len(th_and_e)}")
print(f"  TH only (전체):   {len(th_only)}")

# Score = |diff| × -log10(p)
th_sig['score'] = th_sig['amf_diff'].abs() * (-np.log10(th_sig['pvalue'].clip(1e-300)))
th_only_df = th_sig[th_sig['island_idx'].isin(th_only)]

th_topk_added = set()
print(f"\n  TH-only top-{TOP_K} per cancer:")
for cancer in TARGET_CANCERS:
    sub = th_only_df[th_only_df['cancer'] == cancer].sort_values('score', ascending=False)
    top = sub.drop_duplicates('island_idx').head(TOP_K)
    th_topk_added.update(top['island_idx'].values)
    score_range = f"score {top['score'].min():.1f}~{top['score'].max():.1f}" if len(top) > 0 else "N/A"
    print(f"    {cancer:10s}: {len(top):>4d} islands ({score_range})")

th_set = th_and_e | th_topk_added
print(f"\n  TH selected: {len(th_set)} (TH∩E {len(th_and_e)} + top-K union {len(th_topk_added)})")

# ── 3. 최종 통합 (모두 integer index) ──────────────────────────────────────
print("\n=== 마커셋 통합 ===")

# (B ∪ TH_selected ∪ E) OR C
biology_set = b_set | th_set | e_set
final_set = biology_set | c_set

print(f"  B ∪ TH ∪ E: {len(biology_set)}")
print(f"  + C (Roadmap): {len(c_set)} (C only: {len(c_set - biology_set)})")
print(f"  (B ∪ TH ∪ E) OR C: {len(final_set)}")

# ── 3. 1kb Window 정규화 ────────────────────────────────────────────────────
print("\n=== 1kb Window 정규화 ===")

windows = []
for idx in sorted(final_set):
    chr_col, start, end = cpgi_coords[idx]
    island_size = end - start
    center = (start + end) // 2

    if island_size >= 1000:
        w_start = center - 500
        w_end = center + 500
    else:
        pad = (1000 - island_size) // 2
        w_start = start - pad
        w_end = end + pad
        if w_end - w_start < 1000:
            w_end += 1

    if w_start < 0:
        w_start = 0

    windows.append({
        'island_idx': idx,
        'chr': chr_col,
        'start': w_start,
        'end': w_end,
        'original_start': start,
        'original_end': end,
        'original_size': island_size,
        'in_B': idx in b_set,
        'in_C': idx in c_set,
        'in_TH': idx in th_set,
        'in_E': idx in e_set
    })

windows_df = pd.DataFrame(windows)

# 정렬 및 인덱싱
windows_df = windows_df.sort_values(['chr', 'start']).reset_index(drop=True)
windows_df['window_id'] = range(len(windows_df))

# 메타 컬럼: 포함된 카테고리
def get_category(row):
    cats = []
    if row['in_B']: cats.append('B')
    if row['in_C']: cats.append('C')
    if row['in_TH']: cats.append('TH')
    if row['in_E']: cats.append('E')
    return ','.join(cats)

windows_df['category'] = windows_df.apply(get_category, axis=1)

print(f"  최종 1kb windows: {len(windows_df)}")
print(f"  분포:")
for cat in ['B', 'C', 'TH', 'E']:
    count = (windows_df[f'in_{cat}']).sum()
    print(f"    {cat}: {count}")

# ── 4. 최종 마커셋 TSV 저장 ──────────────────────────────────────────────────
print("\n=== 최종 마커셋 저장 ===")

# CRC.251231.marker.tsv 포맷 호환:
# reg | chr | start | end | original | Gene | label | (추가 컬럼)
output_tsv = OUT / 'cpgi_cancer_tissue_marker_hg38.marker.tsv'

# Vogelstein gene name 매핑
windows_df['gene'] = windows_df['island_idx'].map(b_genes).fillna('NA')

# 출력 컬럼
output_df = pd.DataFrame({
    'reg': windows_df.apply(lambda r: f"{r['chr']}_{r['start']}_{r['end']}", axis=1),
    'chr': windows_df['chr'],
    'start': windows_df['start'],
    'end': windows_df['end'],
    'original': windows_df.apply(lambda r: f"{r['chr']}_{r['original_start']}_{r['original_end']}", axis=1),
    'Gene': windows_df['gene'],
    'label': windows_df['category'],
    'window_id': windows_df['window_id'],
    'in_B': windows_df['in_B'],
    'in_C': windows_df['in_C'],
    'in_TH': windows_df['in_TH'],
    'in_E': windows_df['in_E']
})

output_df.to_csv(output_tsv, sep='\t', index=False)
print(f"  ✓ 저장: {output_tsv}")
print(f"    {len(output_df)} windows")

# ── 5. 요약 ──────────────────────────────────────────────────────────────────
summary_path = OUT / 'marker_set_summary.txt'
with open(summary_path, 'w') as f:
    f.write("=== CpG Island Promoter 마커셋 통합 요약 ===\n\n")
    f.write(f"최종 마커 수: {len(output_df)} (1kb windows)\n\n")
    f.write("카테고리 분포:\n")
    f.write(f"  B  (Vogelstein 125):        {(output_df['in_B']).sum()}\n")
    f.write(f"  C  (Roadmap H3K4me3):       {(output_df['in_C']).sum()}\n")
    f.write(f"  TH (Tumor vs Healthy cfDNA): {(output_df['in_TH']).sum()}\n")
    f.write(f"  E  (Tissue of Origin):      {(output_df['in_E']).sum()}\n")
    f.write(f"\n포함 전략: (B ∪ TH_selected ∪ E) OR C  [|diff|>0.20 & p<0.01]\n")
    f.write(f"  TH 선택: TH∩E 전부({len(th_and_e)}) + TH-only top-{TOP_K}/cancer({len(th_topk_added)}) = {len(th_set)}\n")
    f.write(f"  D (Tumor vs Normal) 제외: cfDNA에서 분류력 없는 D-only 마커 배제\n")
    f.write(f"  B ∪ TH ∪ E: {len(biology_set)}\n")
    f.write(f"  C (Roadmap): {len(c_set)} (C only: {len(c_set - biology_set)})\n")
    f.write(f"  최종: {len(final_set)}\n")
    f.write(f"  (1kb 정규화 후: {len(output_df)})\n\n")
    f.write(f"조직별 genes:\n")
    for gene in sorted(output_df[output_df['Gene']!='NA']['Gene'].unique())[:20]:
        count = (output_df['Gene']==gene).sum()
        f.write(f"  {gene}: {count}\n")

print(f"  ✓ 요약: {summary_path}\n")

print("=== 완료 ===")
print(f"다음 단계: NPY 생성 (2,160 샘플 × {len(output_df)} windows)")
