#!/usr/bin/env python3
"""
불량 HDF5 파일 전수 조사 스크립트
실행: conda run -n gpu_jyj python scan_bad_h5.py
"""
import h5py
import glob
import os
import sys
from collections import defaultdict

INPUT_DIR = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED/Input"
EXPECTED_SHAPE = (5405, 9, 70, 1000)

h5_files = sorted(glob.glob(f"{INPUT_DIR}/*.h5"))
print(f"총 파일 수: {len(h5_files)}개\n")

ok_files = []
bad_files = []
bad_reasons = defaultdict(list)

for i, fpath in enumerate(h5_files):
    fname = os.path.basename(fpath)
    if i % 100 == 0:
        print(f"  진행중... {i}/{len(h5_files)}", flush=True)
    try:
        with h5py.File(fpath, "r") as hf:
            shape = hf["data"].shape
            if shape != EXPECTED_SHAPE:
                bad_files.append(fname)
                bad_reasons[f"shape_mismatch:{shape}"].append(fname)
            else:
                ok_files.append(fname)
    except Exception as e:
        bad_files.append(fname)
        reason = str(e)[:60]
        bad_reasons[reason].append(fname)

print(f"\n{'='*60}")
print(f"✅ 정상: {len(ok_files)}개")
print(f"❌ 불량: {len(bad_files)}개")
print(f"{'='*60}")

# 불량 사유별 분류
print("\n[ 불량 파일 사유별 분류 ]")
for reason, files in bad_reasons.items():
    print(f"\n  사유: {reason}")
    print(f"  건수: {len(files)}개")
    for f in files:
        # MERGE 파일인지 패턴 확인
        tag = " [MERGE]" if "_000000_MERGE" in f else ""
        print(f"    - {f}{tag}")

# 패턴 분석
merge_bad = [f for f in bad_files if "_000000_MERGE" in f]
merge_ok  = [f for f in ok_files  if "_000000_MERGE" in f]
other_bad = [f for f in bad_files if "_000000_MERGE" not in f]

print(f"\n{'='*60}")
print(f"[ 패턴 분석 ]")
print(f"  MERGE 파일 불량: {len(merge_bad)}개")
print(f"  MERGE 파일 정상: {len(merge_ok)}개")
print(f"  일반 파일 불량:  {len(other_bad)}개")

# 불량 파일 목록 저장
out_path = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED/bad_h5_files.txt"
with open(out_path, "w") as f:
    for fname in bad_files:
        f.write(os.path.join(INPUT_DIR, fname) + "\n")
print(f"\n불량 파일 경로 목록 저장: {out_path}")
print(f"{'='*60}\n")
