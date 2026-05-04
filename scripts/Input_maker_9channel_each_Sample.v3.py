#!/usr/bin/env python3
"""
Input_maker_9channel_each_Sample.v3.py

v2 대비 변경사항:
  - 마커 파일 경로를 --marker_file 인자로 받음 (하드코드 제거)
  - argparse 기반 인자 파싱
  - fasta 경로 --fasta 인자 (기본값 유지)
  - 기존 CRC.251231.marker.tsv 및 cpgi_cancer_tissue_marker_hg38.marker.tsv 모두 호환
  - 마커 TSV 필수 컬럼: reg(index), chr, start, end, Gene (나머지는 optional)

Usage:
  python3 Input_maker_9channel_each_Sample.v3.py \
    --marker_file /path/to/marker.tsv \
    --name SAMPLE_NAME \
    --bam /path/to/sample.bam \
    --outpath /path/to/output_dir \
    [--fasta /path/to/reference.fasta] \
    [--window_size 1000] \
    [--depth 70]
"""

import pandas as pd
import pysam
import sys
import numpy as np
import os
import argparse
from collections import defaultdict
from pathlib import Path


# ── Argument Parsing ─────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate 9-channel NPY tensors from BAM for each marker region'
    )
    parser.add_argument('--marker_file', required=True,
                        help='Path to marker TSV file (tab-separated, reg as index)')
    parser.add_argument('--name', required=True,
                        help='Sample name')
    parser.add_argument('--bam', required=True,
                        help='Path to BAM file')
    parser.add_argument('--outpath', required=True,
                        help='Output directory')
    parser.add_argument('--fasta', default='/imbdx/rnd/reference/GRCh38/Homo_sapiens_assembly38.MaskV1.fasta',
                        help='Reference FASTA file path')
    parser.add_argument('--window_size', type=int, default=1000,
                        help='Window size in bp (default: 1000)')
    parser.add_argument('--depth', type=int, default=70,
                        help='Max read depth per region (default: 70)')
    return parser.parse_args()


# ── 9-channel 설명 ───────────────────────────────────────────────────────────
# 1 [구조 정보] CoordConv (절대 위치)
# 2 [구조 정보] Mask (데이터 유무)
# 3 [구조 정보] End-point (절단 위치)
# 4 [후성유전 정보] Methylation (+)
# 5 [후성유전 정보] Methylation (-)
# 6 [서열 정보] Sequence A
# 7 [서열 정보] Sequence T
# 8 [서열 정보] Sequence G
# 9 [서열 정보] Sequence C


def Methylation_read_matrix(bampath, name, region, fasta):
    """
    지정된 영역(region)의 BAM 파일에서 paired-end read를 스티칭하여
    Plus/Minus strand 별로 염기 서열 매트릭스를 생성합니다.
    지정된 영역을 벗어나는 read는 모두 제외합니다.

    Args:
        bampath (str): BAM 파일 경로
        name (str): 샘플 이름
        region (str): 분석할 영역 (예: "chr1:10000-11000")
        fasta (pysam.FastaFile): 참조 유전체 Fasta 파일 핸들러

    Returns:
        tuple: (plus_strand_matrix, minus_strand_matrix)
    """

    # --- 1. 영역 파싱 및 참조 서열 로드 ---
    try:
        tmp = region.split(":")
        chrom = tmp[0]
        region_start = int(tmp[1].split("-")[0])
        region_end = int(tmp[1].split("-")[1])
        fetch_start = region_start
        fetch_end = region_end
    except (IndexError, ValueError) as e:
        raise ValueError(f"Region format is incorrect. Expected 'chr:start-end', but got {region}. Error: {e}")

    samfile = pysam.AlignmentFile(bampath, 'rb')
    ref_seq = fasta.fetch(str(chrom), fetch_start, fetch_end)

    ref_df = pd.DataFrame(list(ref_seq), index=list(range(fetch_start, fetch_end)), columns=['ref'])

    # CpG 사이트 인덱스 찾기
    cpg_indices = ref_df.index[ref_df['ref'].eq('C') & ref_df['ref'].shift(-1).eq('G')]

    # --- 2. Read Pair 그룹화 ---
    read_pairs_plus = defaultdict(lambda: [None, None])
    read_pairs_minus = defaultdict(lambda: [None, None])

    for read in samfile.fetch(chrom, fetch_start, fetch_end):
        # 기본적인 품질 필터링
        if (read.is_qcfail or read.is_duplicate or read.is_supplementary or
            read.is_secondary or read.is_unmapped or not (80 < abs(read.template_length) < 220)):
            continue
        flag = read.flag
        qname = name + ":" + read.query_name

        if flag in [99, 147]:  # Plus strand pairs
            idx = 0 if flag == 99 else 1
            read_pairs_plus[qname][idx] = read
        elif flag in [163, 83]:  # Minus strand pairs
            idx = 0 if flag == 163 else 1
            read_pairs_minus[qname][idx] = read

    samfile.close()

    # --- 3. Read Stitching 및 Matrix 생성 ---
    def process_read_pairs(read_pairs, ref_df_template, exact_start, exact_end):
        stitched_reads_list = []
        for qname, (r1, r2) in read_pairs.items():
            if not (r1 and r2): continue

            r1_is_contained = (exact_start <= r1.reference_start and
                               r1.reference_end <= exact_end)
            r2_is_contained = (exact_start <= r2.reference_start and
                               r2.reference_end <= exact_end)

            if not (r1_is_contained and r2_is_contained):
                continue

            def get_aligned_df(read, col_name):
                aligned_pairs = read.get_aligned_pairs(matches_only=True)
                if not aligned_pairs:
                    return pd.DataFrame(columns=[col_name])
                query_pos, ref_pos = zip(*aligned_pairs)
                bases = [read.query_sequence[i] for i in query_pos]
                return pd.DataFrame({col_name: bases}, index=ref_pos)

            table1 = get_aligned_df(r1, 'R1')
            table2 = get_aligned_df(r2, 'R2')

            stitching = pd.concat([table1, table2], axis=1)
            matched = stitching.dropna()

            if not matched.empty and (matched['R1'] != matched['R2']).sum() <= 1:
                stitched_series = stitching['R1'].fillna(stitching['R2'])
                stitched_series.name = qname
                stitched_reads_list.append(stitched_series)

        if not stitched_reads_list:
            return ref_df_template.copy()

        stitched_df = pd.concat(stitched_reads_list, axis=1)
        return pd.concat([ref_df_template, stitched_df], axis=1)

    plus_matrix = process_read_pairs(read_pairs_plus, ref_df, region_start, region_end)
    minus_matrix = process_read_pairs(read_pairs_minus, ref_df, region_start, region_end)

    # --- 4. 최종 Matrix 후처리 ---
    def finalize_matrix(matrix, cpg_indices, chrom):
        matrix = matrix.dropna(subset=['ref'])
        matrix['label'] = pd.NA
        valid_cpg_indices = cpg_indices.intersection(matrix.index)
        matrix.loc[valid_cpg_indices, 'label'] = 'start'
        matrix.loc[valid_cpg_indices + 1, 'label'] = 'end'
        matrix = matrix.fillna('NA')
        other_cols = [col for col in matrix.columns if col not in ['ref', 'label']]
        matrix = matrix[['ref', 'label'] + other_cols]
        matrix.index = f"{chrom}:" + matrix.index.astype(str)
        return matrix

    plus_ref_final = finalize_matrix(plus_matrix, cpg_indices, chrom)
    minus_ref_final = finalize_matrix(minus_matrix, cpg_indices, chrom)

    return plus_ref_final, minus_ref_final


def analyze_methylation_patterns(plus_df, minus_df):
    """
    CpG 사이트의 메틸레이션 상태를 'M'(Methylated), 'U'(Unmethylated)로 변환
    """
    plus_result = plus_df.copy()
    minus_result = minus_df.copy()

    def process_dataframe(df, strand_type):
        if df.empty:
            return df
        df = df.fillna('NA')
        read_cols = [col for col in df.columns if col not in ['ref', 'label']]
        if not read_cols:
            return df

        start_indices = df.index[df['label'] == 'start']
        processed_mask = pd.DataFrame(False, index=df.index, columns=read_cols)

        for start_idx in start_indices:
            try:
                chrom, pos_str = start_idx.split(':')
                end_pos = int(pos_str) + 1
                end_idx = f"{chrom}:{end_pos}"
            except (ValueError, IndexError):
                continue

            if end_idx not in df.index:
                continue

            for col in read_cols:
                start_base = df.loc[start_idx, col]
                end_base = df.loc[end_idx, col]

                if strand_type == 'plus':
                    if start_base == 'T' and end_base == 'G':
                        df.loc[start_idx, col] = 'U'
                    elif start_base == 'C' and end_base == 'G':
                        df.loc[start_idx, col] = 'M'

                elif strand_type == 'minus':
                    if start_base == 'C' and end_base == 'A':
                        df.loc[start_idx, col] = 'U'
                        df.loc[end_idx, col] = 'G'
                    elif start_base == 'C' and end_base == 'G':
                        df.loc[start_idx, col] = 'M'

        return df

    plus_analyzed_new = process_dataframe(plus_result, 'plus').T
    minus_analyzed_new = process_dataframe(minus_result, 'minus').T
    return plus_analyzed_new, minus_analyzed_new


def adjust_dataframe_rows(df: pd.DataFrame, N: int) -> pd.DataFrame:
    """DataFrame의 행 수를 N개로 조절합니다."""
    current_rows = len(df)

    if current_rows < N:
        rows_to_add = N - current_rows
        na_df = pd.DataFrame('NA', index=range(rows_to_add), columns=df.columns)
        result_df = pd.concat([df, na_df], ignore_index=True)
    elif current_rows > N:
        rows_to_remove = current_rows - N
        indices_to_drop = df.sample(n=rows_to_remove, random_state=42).index
        result_df = df.drop(indices_to_drop)
    else:
        result_df = df
    return result_df


def convert_df_to_tensor(df: pd.DataFrame, channel_format: str = 'channels_first') -> np.ndarray:
    """문자열로 채워진 2D DataFrame을 6채널 딥러닝 텐서로 변환합니다."""
    data_array = df.to_numpy()
    ch1 = (data_array == 'A')
    ch2 = (data_array == 'T')
    ch3 = (data_array == 'G')
    ch4 = np.isin(data_array, ['C', 'U', 'M'])
    ch5 = (data_array == 'M')
    ch6 = (data_array == 'U')

    if channel_format == 'channels_first':
        stack_axis = 0
    elif channel_format == 'channels_last':
        stack_axis = -1
    else:
        raise ValueError("channel_format은 'channels_first' 또는 'channels_last'여야 합니다.")

    stacked_array_bool = np.stack([ch1, ch2, ch3, ch4, ch5, ch6], axis=stack_axis)
    return stacked_array_bool.astype(np.int8)


def get_first_aligned_pos_int(column_series):
    aligned_indices_str = column_series[column_series.isin(['A','T','G','C','R', 'U', 'M'])].index
    if not aligned_indices_str.empty:
        try:
            first_index_str = aligned_indices_str[0]
            return int(first_index_str.split(':')[1])
        except (IndexError, ValueError):
            return np.inf
    else:
        return np.inf


def original_convert(df, ref, conv):
    target_cols = df.columns[df.loc['ref'] == ref]
    target_rows = df.index.difference(['ref', 'label'])
    df.loc[target_rows, target_cols] = df.loc[target_rows, target_cols].replace(conv, ref)
    return df


def fill_range_cumsum(df):
    values = df.values
    rows, cols = values.shape

    is_one = (values == 1)
    row_has_ones = is_one.any(axis=1)

    if not row_has_ones.any():
        return pd.DataFrame(np.zeros_like(values), columns=df.columns)

    valid_rows_idx = np.where(row_has_ones)[0]
    subset = is_one[valid_rows_idx]

    first_idxs = np.argmax(subset, axis=1)
    last_idxs = (cols - 1) - np.argmax(subset[:, ::-1], axis=1)

    events = np.zeros((rows, cols + 1), dtype=int)

    events[valid_rows_idx, first_idxs] += 1
    end_f_idxs = np.minimum(first_idxs + 4, cols)
    events[valid_rows_idx, end_f_idxs] -= 1

    start_l_idxs = np.maximum(0, last_idxs - 4)
    events[valid_rows_idx, start_l_idxs] += 1
    end_l_idxs = np.minimum(last_idxs + 1, cols)
    events[valid_rows_idx, end_l_idxs] -= 1

    result = (events.cumsum(axis=1)[:, :-1] > 0).astype(int)

    return pd.DataFrame(result, columns=df.columns, index=df.index)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # 마커 로드
    marker = pd.read_csv(args.marker_file, index_col=0, sep="\t")

    # 필수 컬럼 검증
    required_cols = ['chr', 'start', 'end']
    missing = [c for c in required_cols if c not in marker.columns]
    if missing:
        print(f"ERROR: marker TSV에 필수 컬럼 누락: {missing}", file=sys.stderr)
        print(f"  현재 컬럼: {list(marker.columns)}", file=sys.stderr)
        sys.exit(1)

    # Gene 컬럼이 없으면 빈 값으로 생성
    if 'Gene' not in marker.columns:
        marker['Gene'] = 'NA'

    window_size = args.window_size
    depth = args.depth
    name = args.name
    bampath = args.bam
    outpath = args.outpath

    fasta = pysam.FastaFile(args.fasta)

    print(f"[Input_maker v3] Sample: {name}")
    print(f"  Marker: {args.marker_file} ({len(marker)} regions)")
    print(f"  BAM: {bampath}")
    print(f"  Output: {outpath}")
    print(f"  Window: {window_size}bp, Depth: {depth}")

    cols = []
    regs = []
    n_total = len(marker)

    for i, reg in enumerate(marker.index):
        regs.append(reg)
        chrm = marker.loc[reg, 'chr']
        start = int(marker.loc[reg, 'start'])
        end = int(marker.loc[reg, 'end'])
        Gene = marker.loc[reg, 'Gene']
        region = f"{chrm}:{start}-{end}"

        plus_ref_final, minus_ref_final = Methylation_read_matrix(bampath, name, region, fasta)
        a = plus_ref_final[list(plus_ref_final)[2:]].T
        b = minus_ref_final[list(minus_ref_final)[2:]].T
        merge = pd.concat([a, b], axis=0)
        comp_table = str.maketrans('ATCG', 'TAGC')
        if merge.empty:
            combined_motif = pd.Series(dtype=float)
        else:
            full_strings = merge.apply(lambda row: "".join(row[row != 'NA'].astype(str)), axis=1)
            front_4 = full_strings.str[:4].value_counts()
            back_4_original = full_strings.str[-4:]
            back_4_revcomp = back_4_original.str.translate(comp_table).str[::-1].value_counts()
            combined_motif = front_4.add(back_4_revcomp, fill_value=0)
        cols.append(combined_motif)

        plus_analyzed, minus_analyzed = analyze_methylation_patterns(plus_ref_final, minus_ref_final)

        # AMF
        M1 = plus_analyzed[plus_analyzed == 'M'].count().sum()
        M2 = minus_analyzed[minus_analyzed == 'M'].count().sum()
        U1 = plus_analyzed[plus_analyzed == 'U'].count().sum()
        U2 = minus_analyzed[minus_analyzed == 'U'].count().sum()
        total_reads = M1 + M2 + U1 + U2
        if total_reads == 0:
            AMF = 'NA'
        else:
            AMF = (M1 + M2) / total_reads
        marker.loc[reg, 'AMF'] = AMF

        # Depth
        depth_w = plus_analyzed.shape[0] + minus_analyzed.shape[0]
        marker.loc[reg, 'depth'] = depth_w

        # SR_ratio
        Frag_lengths_1 = plus_analyzed[plus_analyzed != 'NA'].count(axis=1).value_counts()
        Frag_lengths_2 = minus_analyzed[minus_analyzed != 'NA'].count(axis=1).value_counts()
        combined_lengths = Frag_lengths_1.add(Frag_lengths_2, fill_value=0)
        total_count = combined_lengths[combined_lengths.index <= 150].sum()
        short = combined_lengths[(combined_lengths.index <= 150) & (combined_lengths.index >= 80)].sum()
        long = combined_lengths[(combined_lengths.index <= 220) & (combined_lengths.index >= 170)].sum()
        if short + long == 0:
            SR_ratio = 'NA'
        else:
            SR_ratio = round(short / (short + long), 4)
        marker.loc[reg, 'SR_ratio'] = SR_ratio

        plus_convert = original_convert(plus_analyzed, 'C', 'T')
        minus_convert = original_convert(minus_analyzed, 'G', 'A')
        tmp1 = plus_convert.T
        tmp2 = minus_convert.T
        del tmp1['ref']
        del tmp2['ref']
        del tmp1['label']
        del tmp2['label']

        tmp = pd.concat([tmp1, tmp2], axis=1)
        first_aligned_pos_int_series = tmp.apply(get_first_aligned_pos_int, axis=0)
        sorted_column_series = first_aligned_pos_int_series.sort_values()
        sorted_selected_columns = sorted_column_series.index.tolist()
        new_df = tmp[sorted_selected_columns]
        tmpw = adjust_dataframe_rows(new_df.T, depth)
        tmpw.index = list(tmpw.index)
        tmpw[tmpw == 'NA'] = 0

        n_rows = depth
        n_cols = window_size
        col_values = np.arange(1, n_cols + 1) / 1000

        X_codi_channel = np.tile(col_values, (n_rows, 1))
        Align_channel = tmpw.isin(['A', 'T', 'G', 'C', 'M', 'U', 'N']).astype(int)
        end_position = fill_range_cumsum(Align_channel)

        M_channel = tmpw.isin(['M']).astype(int)
        U_channel = tmpw.isin(['U']).astype(int)

        A_channel = tmpw.isin(['A']).astype(int)
        T_channel = tmpw.isin(['T']).astype(int)
        G_channel = tmpw.isin(['G']).astype(int)
        C_channel = tmpw.isin(['C', 'M', 'U']).astype(int)

        input_format = [
            X_codi_channel,
            Align_channel.values,
            end_position.values,
            M_channel.values,
            U_channel.values,
            A_channel.values,
            T_channel.values,
            G_channel.values,
            C_channel.values
        ]
        cnn_input_data = np.stack(input_format, axis=0)
        save_name = f"{name}.{chrm}_{start}_{end}.npy"
        directory_path = Path(outpath) / name
        directory_path.mkdir(parents=True, exist_ok=True)
        save_path = directory_path / save_name
        np.save(save_path, cnn_input_data)

        # 진행 상황 출력 (100개마다)
        if (i + 1) % 100 == 0 or (i + 1) == n_total:
            print(f"  [{i+1}/{n_total}] {region} done")

    # Feature 저장
    directory_path2 = Path(outpath) / 'Feature'
    directory_path2.mkdir(parents=True, exist_ok=True)
    marker.to_csv(directory_path2 / f"{name}.feature.tsv", sep="\t")
    merge_endmotif = pd.concat(cols, axis=1)
    merge_endmotif.columns = regs
    merge_endmotif.to_csv(directory_path2 / f"{name}.end_motif.csv")

    print(f"\n[완료] {name}: {n_total} regions -> {outpath}/{name}/")


if __name__ == '__main__':
    main()
