#!/usr/bin/env python3
"""
HDF5 호환성 및 데이터 무결성 검증 스크립트
30.CpGI_MCED 프로젝트

실행: conda run -n gpu_jyj python test_h5_compat.py
"""

import h5py
import numpy as np
import glob
import os
import sys

INPUT_DIR = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED/Input"
MARKER_TSV = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED/resource/marker_ref_processed/cpgi_cancer_tissue_marker_hg38.marker.tsv"

EXPECTED_MARKERS = 5405
EXPECTED_CHANNELS = 9
EXPECTED_DEPTH = 70
EXPECTED_WIDTH = 1000

def check_version():
    print("=" * 60)
    print("[ 환경 정보 ]")
    print(f"  Python   : {sys.version.split()[0]}")
    print(f"  h5py     : {h5py.__version__}")
    print(f"  numpy    : {np.__version__}")
    print(f"  HDF5 lib : {h5py.version.hdf5_version}")
    print()

def check_files():
    print("=" * 60)
    print("[ HDF5 파일 현황 ]")
    h5_files = sorted(glob.glob(f"{INPUT_DIR}/*.h5"))
    print(f"  총 파일 수: {len(h5_files)}개")
    if not h5_files:
        print("  ERROR: HDF5 파일을 찾을 수 없습니다!")
        sys.exit(1)
    return h5_files

def check_marker_tsv():
    print("=" * 60)
    print("[ 마커 TSV 확인 ]")
    if not os.path.exists(MARKER_TSV):
        print(f"  ERROR: 마커 파일 없음 → {MARKER_TSV}")
        return None
    import pandas as pd
    df = pd.read_csv(MARKER_TSV, sep="\t")
    print(f"  마커 수       : {len(df)}개 (예상: {EXPECTED_MARKERS})")
    print(f"  컬럼          : {list(df.columns)}")
    print(f"  첫 마커 reg   : {df['reg'].iloc[0]}")
    print(f"  마지막 마커   : {df['reg'].iloc[-1]}")
    print()
    return df

def test_read_single(h5_path, marker_df=None):
    fname = os.path.basename(h5_path)
    print(f"  테스트 파일: {fname}")
    try:
        with h5py.File(h5_path, "r") as hf:
            keys = list(hf.keys())

            # 필수 키 확인
            assert "data" in keys, f"'data' 키 없음. 존재하는 키: {keys}"
            assert "marker_names" in keys, f"'marker_names' 키 없음. 존재하는 키: {keys}"

            # shape 확인
            data_shape = hf["data"].shape
            assert data_shape[0] == EXPECTED_MARKERS,   f"마커 수 불일치: {data_shape[0]} != {EXPECTED_MARKERS}"
            assert data_shape[1] == EXPECTED_CHANNELS,  f"채널 수 불일치: {data_shape[1]} != {EXPECTED_CHANNELS}"
            assert data_shape[2] == EXPECTED_DEPTH,     f"Depth 불일치: {data_shape[2]} != {EXPECTED_DEPTH}"
            assert data_shape[3] == EXPECTED_WIDTH,     f"Width 불일치: {data_shape[3]} != {EXPECTED_WIDTH}"
            print(f"    shape   : {data_shape}  ✓")
            print(f"    dtype   : {hf['data'].dtype}  ✓")

            # marker_names 정렬 확인
            marker_names = hf["marker_names"][:]
            marker_names = [m.decode() if isinstance(m, bytes) else m for m in marker_names]
            print(f"    markers : {len(marker_names)}개  ✓")
            print(f"    첫 marker: {marker_names[0]}")
            print(f"    끝 marker: {marker_names[-1]}")

            # 마커 TSV와 정렬 비교
            if marker_df is not None:
                tsv_regs = list(marker_df["reg"])
                match = sum(a == b for a, b in zip(marker_names, tsv_regs))
                print(f"    TSV 정렬: {match}/{len(tsv_regs)} 일치  {'✓' if match == len(tsv_regs) else '⚠️ 불일치'}")

            # 데이터 실제 읽기 (처음 5개 window)
            chunk = hf["data"][:5].astype(np.float32)
            print(f"    데이터 읽기(5 windows): min={chunk.min():.4f}, max={chunk.max():.4f}  ✓")

        return True
    except Exception as e:
        print(f"    ERROR: {e}")
        return False

def test_multiple_files(h5_files, n=10):
    print("=" * 60)
    print(f"[ {n}개 파일 랜덤 샘플 읽기 테스트 ]")
    import random
    random.seed(42)
    sample = random.sample(h5_files, min(n, len(h5_files)))
    ok, fail = 0, 0
    for f in sample:
        fname = os.path.basename(f)
        try:
            with h5py.File(f, "r") as hf:
                shape = hf["data"].shape
                assert shape == (EXPECTED_MARKERS, EXPECTED_CHANNELS, EXPECTED_DEPTH, EXPECTED_WIDTH)
                _ = hf["data"][:2].astype(np.float32)  # 실제 읽기
            print(f"  ✓  {fname}  {shape}")
            ok += 1
        except Exception as e:
            print(f"  ✗  {fname}  → {e}")
            fail += 1

    print()
    print(f"  결과: {ok}개 성공, {fail}개 실패 / 총 {ok+fail}개")
    return fail == 0

def main():
    print("\n" + "=" * 60)
    print("  CpGI MCED HDF5 호환성 검증")
    print("=" * 60)

    check_version()
    h5_files = check_files()

    marker_df = check_marker_tsv()

    print("=" * 60)
    print("[ 단일 파일 상세 검증 ]")
    ok = test_read_single(h5_files[0], marker_df)

    print()
    multi_ok = test_multiple_files(h5_files, n=10)

    print()
    print("=" * 60)
    if ok and multi_ok:
        print("✅  결론: HDF5 호환성 문제 해결 확인! 다음 단계 진행 가능")
    else:
        print("❌  결론: 일부 파일에서 문제 발생. 위 오류 메시지 확인 필요")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
