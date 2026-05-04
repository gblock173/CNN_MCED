#!/usr/bin/env python3
"""
gastric_subtype_attn.py
Tubular(0) vs Signet ring(1) — 5-fold CV + OOF attention 추출
CDH1 / MLH1 attention rank 비교
"""

import os, sys, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED"
sys.path.insert(0, f"{ROOT}/scripts")

from model import FlatAttentionMIL
from utils import load_config, seed_everything, load_marker_info

cfg  = load_config(ROOT)
mcfg = cfg["mil"]
SEED = cfg["seed"]
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── 마커 (전체 5405, autosome only) ──────────────────────────
mk = load_marker_info(cfg["marker_file"])
sex_chr = {"chrX", "chrY", "chrMT"}
keep_mask = ~mk["chr"].isin(sex_chr).values
keep_idx  = torch.as_tensor(np.where(keep_mask)[0], dtype=torch.long)
mk_keep   = mk[keep_mask].reset_index(drop=True)
N_MARKERS = keep_mask.sum()
print(f"Markers: {N_MARKERS} (autosome only)")

# CDH1 / MLH1 위치 (keep된 마커 내 index)
GENES_OF_INTEREST = ["CDH1", "MLH1", "TP53", "BRCA1", "KRAS"]
gene_idx = {}
for g in GENES_OF_INTEREST:
    hits = mk_keep[mk_keep["Gene"] == g]
    if len(hits):
        gene_idx[g] = hits.index.tolist()   # kept marker index
        print(f"  {g}: kept_idx={hits.index.tolist()}  reg={hits['reg'].values}")
    else:
        print(f"  {g}: not in autosome marker set")

# ── 데이터 ───────────────────────────────────────────────────
subtype_df = pd.read_csv(f"{ROOT}/data/split/gastric_subtype.tsv", sep="\t")
print(f"\nSamples: {len(subtype_df)}")
print(subtype_df["subtype"].value_counts().to_dict())

sample_ids = subtype_df["sample_id"].values
labels     = subtype_df["label"].values          # 0=Tubular, 1=Signet ring

feat_dir = cfg["feature_dir"]

class SubtypeDataset(Dataset):
    def __init__(self, ids, labs):
        self.ids  = ids
        self.labs = labs
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        pt = os.path.join(feat_dir, f"{self.ids[i]}.pt")
        feat = torch.load(pt, map_location="cpu", weights_only=True)
        feat = feat.index_select(0, keep_idx)
        return feat, torch.tensor(self.labs[i], dtype=torch.float32)

# ── 5-fold CV ────────────────────────────────────────────────
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_scores  = np.zeros(len(sample_ids))
oof_attns   = np.zeros((len(sample_ids), N_MARKERS))

fold_aucs = []

for fold, (tr_idx, val_idx) in enumerate(skf.split(sample_ids, labels)):
    seed_everything(SEED + fold)
    print(f"\n── Fold {fold+1}/5  (train={len(tr_idx)}, val={len(val_idx)}) ──")

    tr_ds  = SubtypeDataset(sample_ids[tr_idx], labels[tr_idx])
    val_ds = SubtypeDataset(sample_ids[val_idx], labels[val_idx])

    tr_loader  = DataLoader(tr_ds,  batch_size=16, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    model = FlatAttentionMIL(
        feature_dim=mcfg["feature_dim"], num_classes=1,
        classifier_hidden=mcfg["classifier_hidden"],
        classifier_dropout=mcfg["classifier_dropout"],
        attn_normalize=mcfg["attention"],
    ).to(device)

    n_pos = labels[tr_idx].sum()
    n_neg = len(tr_idx) - n_pos
    pw = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = torch.optim.Adam(model.parameters(), lr=mcfg["lr"])

    best_val, best_state, patience_cnt = float("inf"), None, 0
    PATIENCE = mcfg["patience"]

    for epoch in range(mcfg["epochs"]):
        model.train()
        for feat, lab in tr_loader:
            feat, lab = feat.to(device), lab.to(device)
            optimizer.zero_grad()
            logits, _ = model(feat)
            criterion(logits.squeeze(-1), lab).backward()
            optimizer.step()

        model.eval()
        val_loss, n = 0.0, 0
        with torch.no_grad():
            for feat, lab in val_loader:
                feat, lab = feat.to(device), lab.to(device)
                logits, _ = model(feat)
                val_loss += criterion(logits.squeeze(-1), lab).item() * feat.size(0)
                n += feat.size(0)
        val_loss /= max(n, 1)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
        if patience_cnt >= PATIENCE:
            print(f"  Early stop epoch {epoch+1}, val_loss={best_val:.4f}")
            break

    # OOF inference (attention 추출)
    model.load_state_dict(best_state)
    model.to(device).eval()

    all_scores, all_attns = [], []
    for i in val_idx:
        pt = os.path.join(feat_dir, f"{sample_ids[i]}.pt")
        feat = torch.load(pt, map_location="cpu", weights_only=True)
        feat = feat.index_select(0, keep_idx).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, attn = model(feat)
            score = torch.sigmoid(logits).item()
            attn_np = attn.squeeze(0).squeeze(-1).cpu().numpy()
        all_scores.append(score)
        all_attns.append(attn_np)

    oof_scores[val_idx] = all_scores
    oof_attns[val_idx]  = all_attns

    fold_auc = roc_auc_score(labels[val_idx], all_scores)
    fold_aucs.append(fold_auc)
    print(f"  Fold AUC: {fold_auc:.4f}")

print(f"\n5-fold CV AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
overall_auc = roc_auc_score(labels, oof_scores)
print(f"OOF AUC:      {overall_auc:.4f}")

# ── Subtype별 mean attention ──────────────────────────────────
mask_tub = labels == 0
mask_sig = labels == 1

mean_tub = oof_attns[mask_tub].mean(axis=0)   # (N_MARKERS,)
mean_sig = oof_attns[mask_sig].mean(axis=0)

# CDH1 / MLH1 rank 비교
print(f"\n{'='*60}")
print("Gene attention: rank in Tubular vs Signet ring")
print(f"{'='*60}")
rank_tub = np.argsort(mean_tub)[::-1]
rank_sig = np.argsort(mean_sig)[::-1]
rank_tub_map = {v: i+1 for i, v in enumerate(rank_tub)}
rank_sig_map = {v: i+1 for i, v in enumerate(rank_sig)}

for g, idxs in gene_idx.items():
    for ki in idxs:
        reg = mk_keep.iloc[ki]["reg"]
        r_tub = rank_tub_map[ki]
        r_sig = rank_sig_map[ki]
        a_tub = mean_tub[ki]
        a_sig = mean_sig[ki]
        print(f"  {g:8s} {reg}")
        print(f"    Tubular    : rank={r_tub:4d}/{N_MARKERS}  attn={a_tub:.6f}")
        print(f"    Signet ring: rank={r_sig:4d}/{N_MARKERS}  attn={a_sig:.6f}")
        print(f"    ratio (sig/tub): {a_sig/max(a_tub,1e-9):.2f}x")

# ── Top-20 per subtype ────────────────────────────────────────
print(f"\n{'='*60}")
print("Top-20 attention regions")
print(f"{'='*60}")
for label_val, name, mean_attn in [(0,"Tubular",mean_tub),(1,"Signet ring",mean_sig)]:
    top_idx = np.argsort(mean_attn)[::-1][:20]
    print(f"\n[{name}]")
    for rank, ki in enumerate(top_idx):
        row = mk_keep.iloc[ki]
        print(f"  {rank+1:2d}. {row['reg']:35s} gene={row['Gene']}  label={row['label']}  attn={mean_attn[ki]:.5f}")

# ── 저장 ─────────────────────────────────────────────────────
out_dir = f"{ROOT}/results/gastric_subtype_attn"
os.makedirs(out_dir, exist_ok=True)

np.savez(f"{out_dir}/oof_results.npz",
         sample_ids=sample_ids, labels=labels,
         oof_scores=oof_scores, oof_attns=oof_attns,
         mean_tub=mean_tub, mean_sig=mean_sig,
         region_names=mk_keep["reg"].values)

metrics = {"fold_aucs": fold_aucs, "mean_auc": float(np.mean(fold_aucs)),
           "std_auc": float(np.std(fold_aucs)), "oof_auc": float(overall_auc)}
with open(f"{out_dir}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\nSaved: {out_dir}/")
