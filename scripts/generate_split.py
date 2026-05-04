#!/usr/bin/env python3
"""
data/split/train.tsv, test.tsv 재생성
xlsx (lovemun) + sample_list_cfDNA.tsv 기준
"""
import pandas as pd
import os

# ── 경로 ──
XLSX = "/imbdx/rnd/ALScreen/dev/lovemun/00_sample_info/15Cancer_sample_information_2603_ARPA.xlsx"
SAMPLE_LIST = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED/resource/marker_ref_processed/sample_list_cfDNA.tsv"
INPUT_DIR = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED/Input"
OUT_DIR = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED/data/split"

# ── 대상 암종 ──
TARGETS = ["healthy", "colon", "lung", "liver", "gastric", "ovarian", "pancreas"]

# ── label 매핑 ──
MULTICLASS_MAP = {
    "healthy": 0, "colon": 1, "lung": 2, "liver": 3,
    "gastric": 4, "ovarian": 5, "pancreas": 6
}

# ── 로드 ──
df = pd.read_excel(XLSX, sheet_name="15Cancer_ARPA")
sl = pd.read_csv(SAMPLE_LIST, sep="\t")

# xlsx: 대상 암종 + Train/Test만
df_tt = df[df["CancerType"].isin(TARGETS) & df["Split_F"].isin(["Train", "Test"])].copy()
print(f"xlsx Train+Test 대상: {len(df_tt)}")

# sample_list와 조인 (AnalysisID → sample_name)
merged = df_tt.merge(sl[["sample_name", "AnalysisID"]], on="AnalysisID", how="inner")
print(f"sample_list 매칭: {len(merged)}")

# h5 존재 확인
h5_set = set(f.replace(".h5", "") for f in os.listdir(INPUT_DIR) if f.endswith(".h5"))
merged["has_h5"] = merged["sample_name"].isin(h5_set)
n_no_h5 = (~merged["has_h5"]).sum()
if n_no_h5 > 0:
    print(f"⚠️ h5 없는 샘플 {n_no_h5}개 제외")
    merged = merged[merged["has_h5"]].copy()

# ── 컬럼 생성 ──
merged["sample_id"] = merged["sample_name"]
merged["h5_path"] = merged["sample_name"].apply(lambda x: os.path.join(INPUT_DIR, f"{x}.h5"))
merged["cancer_type"] = merged["CancerType"]
merged["split"] = merged["Split_F"]
merged["label_binary"] = (merged["CancerType"] != "healthy").astype(int)
merged["label_multiclass"] = merged["CancerType"].map(MULTICLASS_MAP)

out_cols = ["sample_id", "h5_path", "cancer_type", "split", "label_binary", "label_multiclass"]

# ── 저장 ──
os.makedirs(OUT_DIR, exist_ok=True)

train = merged[merged["split"] == "Train"][out_cols].sort_values("sample_id").reset_index(drop=True)
test = merged[merged["split"] == "Test"][out_cols].sort_values("sample_id").reset_index(drop=True)

train.to_csv(os.path.join(OUT_DIR, "train.tsv"), sep="\t", index=False)
test.to_csv(os.path.join(OUT_DIR, "test.tsv"), sep="\t", index=False)

print(f"\n=== 결과 ===")
print(f"train.tsv: {len(train)} samples")
print(f"test.tsv:  {len(test)} samples")
print(f"합계:      {len(train) + len(test)}")
print(f"\n--- Train cancer_type ---")
print(train["cancer_type"].value_counts().sort_index().to_string())
print(f"\n--- Test cancer_type ---")
print(test["cancer_type"].value_counts().sort_index().to_string())
