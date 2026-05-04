#!/usr/bin/env python3
"""
generate_gastric_subtype.py — Gastric subtype 라벨 생성 (Task 3)

xlsx 'subtype' 컬럼에서 Gastric 샘플의 subtype 추출 →
data/split/gastric_subtype.tsv 생성.

분포:
  Tubular adenocarcinoma:       60  (label=0)
  Signet ring cell carcinoma:   28  (label=1)
  Papillary adenocarcinoma NOS:  3  (샘플 수 부족, 제외)
  GIST:                          1  (제외)
  "0" (unspecified):            63  (제외)

Output: data/split/gastric_subtype.tsv (88 samples)
  Columns: sample_id, h5_path, split, subtype, label

Usage:
  python3 generate_gastric_subtype.py
"""

import os
import sys
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from utils import load_config

SUBTYPE_LABEL_MAP = {
    "Tubular adenocarcinoma": 0,
    "Signet ring cell carcinoma": 1,
}


def main():
    cfg = load_config()

    # 1. 기존 train/test split 로드
    train_df = pd.read_csv(os.path.join(cfg["split_dir"], "train.tsv"), sep="\t")
    test_df = pd.read_csv(os.path.join(cfg["split_dir"], "test.tsv"), sep="\t")
    train_df["split"] = "Train"
    test_df["split"] = "Test"
    split_df = pd.concat([train_df, test_df], ignore_index=True)
    print(f"Total split samples: {len(split_df)}")

    # Gastric only
    gastric_split = split_df[split_df["cancer_type"] == "gastric"].copy()
    print(f"Gastric samples in split: {len(gastric_split)}")

    # 2. xlsx에서 subtype 가져오기
    xlsx = cfg["sample_info_xlsx"]
    xlsx_df = pd.read_excel(xlsx, sheet_name="15Cancer_ARPA")
    gastric_xlsx = xlsx_df[xlsx_df["CancerType"].astype(str).str.lower() == "gastric"].copy()
    print(f"Gastric in xlsx: {len(gastric_xlsx)}")

    # sample_id 포맷: "ASC2544_230428_HW25M" → AnalysisID = "ASC2544"
    # xlsx의 AnalysisID(예: "ASC2544")와 매칭
    gastric_split["AnalysisID"] = gastric_split["sample_id"].str.split("_").str[0]
    gastric_xlsx_sub = gastric_xlsx[["AnalysisID", "subtype"]]
    merged = gastric_split.merge(gastric_xlsx_sub, on="AnalysisID", how="left")

    # subtype 매핑 가능한 것만 유지
    merged["label"] = merged["subtype"].map(SUBTYPE_LABEL_MAP)
    before = len(merged)
    filtered = merged[merged["label"].notna()].copy()
    filtered["label"] = filtered["label"].astype(int)
    print(f"Filtered to 2 subtypes: {len(filtered)} / {before}")

    # 분포
    print("\nSubtype distribution:")
    print(filtered.groupby(["split", "subtype"]).size().unstack(fill_value=0))

    # 3. 저장
    out_cols = ["sample_id", "h5_path", "split", "subtype", "label"]
    out_path = os.path.join(cfg["split_dir"], "gastric_subtype.tsv")
    filtered[out_cols].to_csv(out_path, sep="\t", index=False)

    print(f"\n✅ Saved: {out_path}")
    print(f"   Total: {len(filtered)} samples")
    print(f"   Label 0 (Tubular): {(filtered['label']==0).sum()}")
    print(f"   Label 1 (Signet ring): {(filtered['label']==1).sum()}")
    print(f"\n💡 Task 3은 5-fold CV로 진행 (샘플 수가 적어 test split 분리 안 함)")


if __name__ == "__main__":
    main()
