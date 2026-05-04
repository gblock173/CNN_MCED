#!/usr/bin/env python3
"""
기존 binary_gastric_autosome 모델로 gastric subtype attention 비교
Tubular(0) vs Signet ring(1) — 학습 없이 inference만
"""

import os, sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu

ROOT = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED"
sys.path.insert(0, f"{ROOT}/scripts")

from model import FlatAttentionMIL
from utils import load_config, load_marker_info

cfg  = load_config(ROOT)
mcfg = cfg["mil"]
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ── 마커 (autosome only) ──────────────────────────────────────
mk = load_marker_info(cfg["marker_file"])
sex_chr = {"chrX", "chrY", "chrMT"}
keep_mask = ~mk["chr"].isin(sex_chr).values
keep_idx  = torch.as_tensor(np.where(keep_mask)[0], dtype=torch.long)
mk_keep   = mk[keep_mask].reset_index(drop=True)
N = keep_mask.sum()

# ── 모델 로드 ─────────────────────────────────────────────────
model = FlatAttentionMIL(
    feature_dim=mcfg["feature_dim"], num_classes=1,
    classifier_hidden=mcfg["classifier_hidden"],
    classifier_dropout=mcfg["classifier_dropout"],
    attn_normalize=mcfg["attention"],
)
model_path = f"{ROOT}/models/mil/binary_gastric_autosome/best_model.pt"
model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
model.to(device).eval()
print(f"Model: {model_path}")

# ── Gastric subtype 샘플 ──────────────────────────────────────
df = pd.read_csv(f"{ROOT}/data/split/gastric_subtype.tsv", sep="\t")
print(f"Samples: {df['subtype'].value_counts().to_dict()}")

# ── Attention 추출 ────────────────────────────────────────────
feat_dir = cfg["feature_dir"]
records = []
for _, row in df.iterrows():
    pt = os.path.join(feat_dir, f"{row['sample_id']}.pt")
    if not os.path.exists(pt):
        continue
    feat = torch.load(pt, map_location="cpu", weights_only=True)
    feat = feat.index_select(0, keep_idx).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, attn = model(feat)
        score = torch.sigmoid(logits).item()
        attn_np = attn.squeeze(0).squeeze(-1).cpu().numpy()
    records.append({"sample_id": row["sample_id"], "subtype": row["subtype"],
                    "label": row["label"], "score": score, "attn": attn_np})

print(f"Extracted: {len(records)} samples\n")

# ── Score 비교 ────────────────────────────────────────────────
tub = [r for r in records if r["label"] == 0]
sig = [r for r in records if r["label"] == 1]
tub_scores = np.array([r["score"] for r in tub])
sig_scores = np.array([r["score"] for r in sig])
print(f"Cancer score  Tubular:     mean={tub_scores.mean():.3f}  median={np.median(tub_scores):.3f}")
print(f"Cancer score  Signet ring: mean={sig_scores.mean():.3f}  median={np.median(sig_scores):.3f}")
stat, pval = mannwhitneyu(tub_scores, sig_scores, alternative="two-sided")
print(f"MWU p-value: {pval:.4f}\n")

# ── Mean attention per subtype ────────────────────────────────
mean_tub = np.stack([r["attn"] for r in tub]).mean(axis=0)
mean_sig = np.stack([r["attn"] for r in sig]).mean(axis=0)

rank_tub = {v: i+1 for i, v in enumerate(np.argsort(mean_tub)[::-1])}
rank_sig = {v: i+1 for i, v in enumerate(np.argsort(mean_sig)[::-1])}

# ── 유전자별 attention 비교 ───────────────────────────────────
GENES = ["CDH1", "MLH1", "TP53", "BRCA1", "KRAS", "MYD88", "SETD2"]
print(f"{'='*65}")
print(f"{'Gene':<8} {'Region':<35} {'Tub rank':>8} {'Sig rank':>8} {'Tub attn':>10} {'Sig attn':>10} {'ratio':>6}")
print(f"{'='*65}")
for g in GENES:
    hits = mk_keep[mk_keep["Gene"] == g]
    for ki in hits.index:
        reg = mk_keep.iloc[ki]["reg"]
        rt = rank_tub[ki]; rs = rank_sig[ki]
        at = mean_tub[ki]; as_ = mean_sig[ki]
        ratio = as_ / max(at, 1e-9)
        print(f"{g:<8} {reg:<35} {rt:>8} {rs:>8} {at:>10.6f} {as_:>10.6f} {ratio:>6.2f}x")

# ── Top-20 per subtype ────────────────────────────────────────
print(f"\n{'='*65}")
for name, mean_a in [("Tubular", mean_tub), ("Signet ring", mean_sig)]:
    top = np.argsort(mean_a)[::-1][:20]
    print(f"\n[{name}]")
    for rank, ki in enumerate(top):
        r = mk_keep.iloc[ki]
        print(f"  {rank+1:2d}. {r['reg']:<35} gene={r['Gene']:<8} label={r['label']:<8} attn={mean_a[ki]:.5f}")

# ── Per-region MWU (상위 차등 region) ────────────────────────
print(f"\n{'='*65}")
print("Top differentially attended regions (MWU, Signet ring > Tubular)")
tub_mat = np.stack([r["attn"] for r in tub])
sig_mat = np.stack([r["attn"] for r in sig])
pvals, stats = [], []
for i in range(N):
    s, p = mannwhitneyu(sig_mat[:, i], tub_mat[:, i], alternative="greater")
    stats.append(s); pvals.append(p)
pvals = np.array(pvals)
top_diff = np.argsort(pvals)[:20]
for ki in top_diff:
    r = mk_keep.iloc[ki]
    print(f"  {r['reg']:<35} gene={r['Gene']:<8} label={r['label']:<8} p={pvals[ki]:.4f}  sig={mean_sig[ki]:.5f}  tub={mean_tub[ki]:.5f}")

# ── 저장 ─────────────────────────────────────────────────────
out = f"{ROOT}/results/gastric_subtype_attn"
os.makedirs(out, exist_ok=True)
np.savez(f"{out}/gastric_model_subtype_attn.npz",
         mean_tub=mean_tub, mean_sig=mean_sig,
         region_names=mk_keep["reg"].values, pvals=np.array(pvals))
print(f"\nSaved: {out}/gastric_model_subtype_attn.npz")
