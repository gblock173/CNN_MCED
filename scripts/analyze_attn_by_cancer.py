#!/usr/bin/env python3
"""
analyze_attn_by_cancer.py
binary_pan_cancer_THB_autosome 모델의 attention을 암종별로 비교.
"""

import os, sys, numpy as np, pandas as pd, torch

ROOT = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED"
sys.path.insert(0, f"{ROOT}/scripts")

from model import FlatAttentionMIL
from utils import load_config, load_split, load_marker_info, filter_task_samples

cfg = load_config(ROOT)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- 마커: TH∪B, autosome only ---
marker_df = load_marker_info(cfg["marker_file"])
thb_mask   = marker_df["in_TH"].values | marker_df["in_B"].values
sex_mask   = ~marker_df["chr"].isin({"chrX", "chrY", "chrMT"}).values
keep_mask  = thb_mask & sex_mask
keep_idx   = torch.as_tensor(np.where(keep_mask)[0], dtype=torch.long)
marker_sub = marker_df[keep_mask].reset_index(drop=True)
region_names = marker_sub["reg"].values
print(f"Markers: {keep_mask.sum()} (TH∪B autosome)")

# --- 모델 ---
mcfg = cfg["mil"]
model = FlatAttentionMIL(
    feature_dim=mcfg["feature_dim"], num_classes=1,
    classifier_hidden=mcfg["classifier_hidden"],
    classifier_dropout=mcfg["classifier_dropout"],
    attn_normalize=mcfg["attention"],
)
model_path = f"{ROOT}/models/mil/binary_pan_cancer_THB_autosome/best_model.pt"
model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
model.to(device).eval()

# --- 테스트 샘플 (cancer only) ---
test_df = load_split(cfg["split_dir"], "test")
cancer_df = test_df[test_df["label_binary"] == 1].reset_index(drop=True)
print(f"Cancer test samples: {len(cancer_df)}")
print(cancer_df["cancer_type"].value_counts().to_dict())

# --- attention 추출 ---
results = []
for _, row in cancer_df.iterrows():
    pt = os.path.join(cfg["feature_dir"], f"{row['sample_id']}.pt")
    if not os.path.exists(pt):
        continue
    feat = torch.load(pt, map_location="cpu", weights_only=True)
    feat = feat.index_select(0, keep_idx).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, attn = model(feat)
        score = torch.sigmoid(logits).item()
        attn_np = attn.squeeze(0).squeeze(-1).cpu().numpy()
    results.append({
        "sample_id":   row["sample_id"],
        "cancer_type": row["cancer_type"],
        "score":       score,
        "attn":        attn_np,
    })

print(f"\nExtracted: {len(results)} samples")

# --- 암종별 mean attention ---
cancer_types = sorted(set(r["cancer_type"] for r in results))
mean_attn = {}
for ct in cancer_types:
    attn_stack = np.stack([r["attn"] for r in results if r["cancer_type"] == ct])
    mean_attn[ct] = attn_stack.mean(axis=0)

# --- Top-20 regions per cancer type ---
TOP_K = 20
print(f"\n{'='*70}")
print(f"Top-{TOP_K} attention regions per cancer type")
print(f"{'='*70}")

rows = []
for ct in cancer_types:
    ma = mean_attn[ct]
    top_idx = np.argsort(ma)[::-1][:TOP_K]
    print(f"\n[{ct.upper()}]")
    for rank, i in enumerate(top_idx):
        gene = marker_sub.iloc[i].get("Gene", "NA")
        lbl  = marker_sub.iloc[i].get("label", "NA")
        print(f"  {rank+1:2d}. {region_names[i]:30s}  attn={ma[i]:.5f}  gene={gene}  label={lbl}")
        rows.append({"cancer_type": ct, "rank": rank+1, "region": region_names[i],
                     "mean_attn": float(ma[i]), "gene": str(gene), "label": str(lbl)})

# --- 암종별 top1 region 차이 분석 ---
print(f"\n{'='*70}")
print("Top-1 region per cancer type")
print(f"{'='*70}")
for ct in cancer_types:
    ma = mean_attn[ct]
    i = np.argmax(ma)
    gene = marker_sub.iloc[i].get("Gene", "NA")
    print(f"  {ct:10s}: {region_names[i]:30s}  gene={gene}  attn={ma[i]:.5f}")

# --- 공통 top20 vs 암종 특이적 분석 ---
all_top20 = {}
for ct in cancer_types:
    all_top20[ct] = set(region_names[np.argsort(mean_attn[ct])[::-1][:20]])

common = set.intersection(*all_top20.values())
print(f"\nCommon top-20 regions (all cancer types): {len(common)}")
for r in sorted(common):
    idx = np.where(region_names == r)[0][0]
    gene = marker_sub.iloc[idx].get("Gene", "NA")
    print(f"  {r:30s}  gene={gene}")

# --- 저장 ---
out_dir = f"{ROOT}/results/binary_pan_cancer_THB_autosome"
os.makedirs(out_dir, exist_ok=True)
pd.DataFrame(rows).to_csv(f"{out_dir}/top_regions_by_cancer.tsv", sep="\t", index=False)

# mean_attn matrix 저장
mat = np.stack([mean_attn[ct] for ct in cancer_types])  # (6, N_markers)
np.savez(f"{out_dir}/mean_attn_by_cancer.npz",
         matrix=mat, cancer_types=np.array(cancer_types), region_names=region_names)
print(f"\nSaved: {out_dir}/top_regions_by_cancer.tsv")
print(f"Saved: {out_dir}/mean_attn_by_cancer.npz")
