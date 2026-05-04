#!/usr/bin/env python3
"""
샘플 매니페스트 생성 스크립트
Excel → H5 파일 매핑 + Train/Test split 생성

실행: conda run -n gpu_jyj python scripts/prepare_sample_manifest.py

출력:
  data/sample_manifest.tsv   : 전체 샘플 정보 (sample_id, h5_path, cancer_type, split, label_binary, label_multiclass)
  data/split/train.tsv       : Train 샘플 목록
  data/split/test.tsv        : Test 샘플 목록
"""

import os
import pandas as pd
from pathlib import Path

# ─── 경로 설정 ────────────────────────────────────────────────
BASE_DIR    = Path("/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED")
INPUT_DIR   = BASE_DIR / "Input"
OUTPUT_DIR  = BASE_DIR / "data"
SPLIT_DIR   = OUTPUT_DIR / "split"

XLSX_PATH   = Path("/imbdx/rnd/ALScreen/dev/lovemun/00_sample_info/15Cancer_sample_information_2603_ARPA.xlsx")
SHEET_NAME  = "15Cancer_ARPA"

# ─── 사용할 암종 및 레이블 정의 ──────────────────────────────
# (Excel CancerType 값 → 표준 이름)
# 실제 값은 아래 진단 출력으로 확인 후 수정 가능
CANCER_TYPE_MAP = {
    # 소문자/대문자 모두 처리
    "healthy"     : "healthy",
    "Healthy"     : "healthy",
    "normal"      : "healthy",
    "Normal"      : "healthy",
    "colon"       : "colon",
    "Colon"       : "colon",
    "colorectal"  : "colon",
    "Colorectal"  : "colon",
    "lung"        : "lung",
    "Lung"        : "lung",
    "liver"       : "liver",
    "Liver"       : "liver",
    "gastric"     : "gastric",
    "Gastric"     : "gastric",
    "stomach"     : "gastric",
    "Stomach"     : "gastric",
    "ovarian"     : "ovarian",
    "Ovarian"     : "ovarian",
    "ovary"       : "ovarian",
    "Ovary"       : "ovarian",
    "pancreas"    : "pancreas",
    "Pancreas"    : "pancreas",
    "pancreatic"  : "pancreas",
    "Pancreatic"  : "pancreas",
    "gallbladder" : "gallbladder",
    "Gallbladder" : "gallbladder",
}

TARGET_CANCERS = ["healthy", "colon", "lung", "liver", "gastric", "ovarian", "pancreas"]  # gallbladder 제외

# Binary label: healthy=0, cancer=1
BINARY_LABEL = {ct: (0 if ct == "healthy" else 1) for ct in TARGET_CANCERS}

# Multi-class label (6 암종 + healthy = 7 classes)
MULTICLASS_LABEL = {
    "healthy"  : 0,
    "colon"    : 1,
    "lung"     : 2,
    "liver"    : 3,
    "gastric"  : 4,
    "ovarian"  : 5,
    "pancreas" : 6,
}

def bam_path_to_sample_id(bam_path: str) -> str:
    """
    BAM 경로에서 sample_id 추출.
    예: /imbdx/.../220729_HKJFN/ASC1480_220729_HKJFN/03.bam/ASC1480_...bam
        → "ASC1480_220729_HKJFN"
    """
    if not isinstance(bam_path, str) or bam_path.strip() in ("-", "", "nan"):
        return None
    parts = Path(bam_path).parts
    # 03.bam 앞의 디렉토리가 sample_id
    try:
        bam_idx = list(parts).index("03.bam")
        return parts[bam_idx - 1]
    except (ValueError, IndexError):
        # fallback: BAM 파일명에서 추출
        fname = Path(bam_path).stem
        # 첫 번째 '.addrg' 이전 부분
        return fname.split(".addrg")[0] if ".addrg" in fname else fname

def main():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    # ─── 1. Excel 로드 ─────────────────────────────────────────
    print(f"Excel 로드: {XLSX_PATH}")
    df = pd.read_excel(XLSX_PATH, sheet_name=SHEET_NAME)
    print(f"  전체 행 수: {len(df)}")
    print(f"  컬럼: {list(df.columns)}")

    # ─── 2. 진단: CancerType 고유값 출력 ──────────────────────
    print(f"\n[ CancerType 고유값 ]")
    for ct in sorted(df["CancerType"].dropna().unique()):
        print(f"  '{ct}'")

    # ─── 3. Split_F 고유값 출력 ───────────────────────────────
    print(f"\n[ Split_F 고유값 ]")
    for s in sorted(df["Split_F"].dropna().unique()):
        print(f"  '{s}'")

    # ─── 4. 필터링 ────────────────────────────────────────────
    # Split_F: Train 또는 Test만
    df = df[df["Split_F"].isin(["Train", "Test"])].copy()
    print(f"\nSplit_F 필터 후: {len(df)}행")

    # BAM path 있는 것만
    df = df[df["WGMS_100G_bampath"].notna()].copy()
    df = df[~df["WGMS_100G_bampath"].astype(str).str.strip().isin(["-", "", "nan"])].copy()
    print(f"BAM path 있는 것: {len(df)}행")

    # sample_id 추출
    df["sample_id"] = df["WGMS_100G_bampath"].apply(bam_path_to_sample_id)
    df = df[df["sample_id"].notna()].copy()

    # H5 파일 경로 (없으면 None)
    df["h5_path"] = df["sample_id"].apply(
        lambda sid: str(INPUT_DIR / f"{sid}.h5") if (INPUT_DIR / f"{sid}.h5").exists() else None
    )

    # cancer_type 표준화
    df["cancer_type_std"] = df["CancerType"].map(CANCER_TYPE_MAP)

    # ─── 5. 진단: 매핑 안 된 암종 확인 ──────────────────────
    unmapped = df[df["cancer_type_std"].isna()]["CancerType"].unique()
    if len(unmapped) > 0:
        print(f"\n⚠️  매핑 안 된 CancerType (CANCER_TYPE_MAP에 추가 필요):")
        for ct in unmapped:
            print(f"  '{ct}'")

    # ─── 6. 타겟 암종만 필터 ─────────────────────────────────
    df = df[df["cancer_type_std"].isin(TARGET_CANCERS)].copy()
    print(f"\n타겟 암종 필터 후: {len(df)}행")

    # ─── 7. H5 파일 존재 여부 통계 ───────────────────────────
    h5_exists = df["h5_path"].notna().sum()
    h5_missing = df["h5_path"].isna().sum()
    print(f"\n[ H5 파일 현황 ]")
    print(f"  존재:   {h5_exists}개")
    print(f"  없음:   {h5_missing}개 (Input 생성 중이거나 BAM 불량)")

    # ─── 8. 레이블 부여 ───────────────────────────────────────
    df["label_binary"]     = df["cancer_type_std"].map(BINARY_LABEL)
    df["label_multiclass"] = df["cancer_type_std"].map(MULTICLASS_LABEL)

    # ─── 9. 최종 컬럼 선택 ───────────────────────────────────
    manifest = df[["sample_id", "h5_path", "cancer_type_std", "Split_F",
                   "label_binary", "label_multiclass"]].copy()
    manifest.columns = ["sample_id", "h5_path", "cancer_type", "split",
                        "label_binary", "label_multiclass"]

    # ─── 10. 통계 요약 ────────────────────────────────────────
    print(f"\n[ 최종 샘플 분포 ]")
    print(manifest.groupby(["cancer_type", "split"]).size().unstack(fill_value=0).to_string())

    # ─── 11. 저장 ─────────────────────────────────────────────
    # 전체 매니페스트
    manifest_path = OUTPUT_DIR / "sample_manifest.tsv"
    manifest.to_csv(manifest_path, sep="\t", index=False)
    print(f"\n저장: {manifest_path}")

    # Train / Test 분리 (h5 존재하는 것만)
    manifest_h5 = manifest[manifest["h5_path"].notna()].copy()

    train_df = manifest_h5[manifest_h5["split"] == "Train"]
    test_df  = manifest_h5[manifest_h5["split"] == "Test"]

    train_path = SPLIT_DIR / "train.tsv"
    test_path  = SPLIT_DIR / "test.tsv"
    train_df.to_csv(train_path, sep="\t", index=False)
    test_df.to_csv(test_path,  sep="\t", index=False)

    print(f"저장: {train_path}  ({len(train_df)}개)")
    print(f"저장: {test_path}   ({len(test_df)}개)")

    # H5 없는 missing 목록도 저장 (나중에 재생성 참고용)
    missing = manifest[manifest["h5_path"].isna()]
    if len(missing) > 0:
        missing_path = OUTPUT_DIR / "missing_h5_samples.tsv"
        missing.to_csv(missing_path, sep="\t", index=False)
        print(f"저장: {missing_path}  ({len(missing)}개, H5 없는 샘플)")

    print("\n✅  완료!")

if __name__ == "__main__":
    main()
