#!/usr/bin/env python3
"""
2_train_mil.py — Stage 2: Flat Attention MIL 학습

Pre-extracted features (5405, 256) .pt 파일을 사용하여
FlatAttentionMIL 모델을 학습.

Tasks:
  - binary_colon, binary_gastric, binary_lung, binary_liver,
    binary_ovarian, binary_pancreas  (각각 해당 cancer vs healthy)
  - multiclass  (6-class cancer type classification, tumor only)

Usage:
  python3 2_train_mil.py --task binary_colon
  python3 2_train_mil.py --task multiclass
  python3 2_train_mil.py --task all          # 모든 task 순차 실행
  python3 2_train_mil.py --task binary_colon --gpu 1
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from model import FlatAttentionMIL
from utils import (
    load_config, seed_everything, load_split, load_marker_info,
    EarlyStopping, compute_metrics, filter_task_samples
)

# 6 cancer types (gallbladder 제외)
CANCER_TYPES = ["colon", "gastric", "lung", "liver", "ovarian", "pancreas"]
ALL_TASKS = (
    [f"binary_{c}" for c in CANCER_TYPES]
    + ["binary_pan_cancer", "multiclass"]
)


# ============================================================
# Dataset
# ============================================================
class FeatureDataset(Dataset):
    """Pre-extracted (5405, 256) feature .pt 로드.

    keep_mask (선택): (N_all,) bool ndarray — True 인 region 만 남김.
      예: chrX+chrY 제거 시 (5288,) 로 축소.
    """

    def __init__(self, sample_ids, feature_dir, labels, keep_mask=None):
        self.sample_ids = sample_ids
        self.feature_dir = feature_dir
        self.labels = labels
        if keep_mask is not None:
            self.keep_idx = torch.as_tensor(np.where(keep_mask)[0], dtype=torch.long)
        else:
            self.keep_idx = None
        # 존재하는 파일만 필터
        self.valid_idx = []
        for i, sid in enumerate(sample_ids):
            pt_path = os.path.join(feature_dir, f"{sid}.pt")
            if os.path.exists(pt_path):
                self.valid_idx.append(i)
        if len(self.valid_idx) < len(sample_ids):
            print(f"  Missing .pt: {len(sample_ids) - len(self.valid_idx)}")

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, idx):
        real_idx = self.valid_idx[idx]
        sid = self.sample_ids[real_idx]
        pt_path = os.path.join(self.feature_dir, f"{sid}.pt")
        feat = torch.load(pt_path, map_location="cpu", weights_only=True)  # (5405, 256)
        if self.keep_idx is not None:
            feat = feat.index_select(0, self.keep_idx)  # (N_kept, 256)
        label = self.labels[real_idx]
        return feat, torch.tensor(label, dtype=torch.long)


# ============================================================
# Training
# ============================================================
def train_task(task_name, cfg, device):
    """하나의 task에 대해 MIL 학습 수행."""
    print(f"\n{'='*60}")
    print(f"  Task: {task_name}")
    print(f"{'='*60}")

    mcfg = cfg["mil"]
    seed_everything(cfg["seed"])

    # 데이터 준비
    train_df = load_split(cfg["split_dir"], "train")
    test_df = load_split(cfg["split_dir"], "test")

    train_filt, label_col, num_classes = filter_task_samples(train_df, task_name)
    test_filt, _, _ = filter_task_samples(test_df, task_name)

    train_ids = train_filt["sample_id"].values
    train_labels = train_filt[label_col].values.astype(int)
    test_ids = test_filt["sample_id"].values
    test_labels = test_filt[label_col].values.astype(int)

    print(f"  Train: {len(train_ids)}, Test: {len(test_ids)}")
    print(f"  num_classes: {num_classes}, label_col: {label_col}")

    # keep_mask 준비
    keep_mask = None
    subset = cfg.get("_marker_subset", "")
    if subset or cfg.get("_drop_sex_chr", False):
        marker_df = load_marker_info(cfg["marker_file"])
        keep_mask = np.ones(len(marker_df), dtype=bool)

        if subset:
            col_map = {"TH": "in_TH", "B": "in_B", "C": "in_C", "E": "in_E"}
            parts = subset.split("_")
            sub_mask = np.zeros(len(marker_df), dtype=bool)
            for p in parts:
                col = col_map.get(p)
                if col is None:
                    raise ValueError(f"Unknown marker subset token: {p}")
                sub_mask |= marker_df[col].values
            keep_mask &= sub_mask
            print(f"  Marker subset '{subset}': {keep_mask.sum()} / {len(keep_mask)}")

        if cfg.get("_drop_sex_chr", False):
            drop_chr = {"chrX", "chrY", "chrMT"}
            sex_mask = ~marker_df["chr"].isin(drop_chr).values
            keep_mask &= sex_mask
            n_drop = int((~sex_mask).sum())
            print(f"  drop_sex_chr: dropped {n_drop}, kept {keep_mask.sum()}")

    if keep_mask is not None and keep_mask.all():
        keep_mask = None

    # Train/Val split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=mcfg["val_ratio"],
                                  random_state=cfg["seed"])
    train_idx, val_idx = next(sss.split(train_ids, train_labels))

    feature_dir = cfg["feature_dir"]
    train_ds = FeatureDataset(train_ids[train_idx], feature_dir,
                              train_labels[train_idx], keep_mask=keep_mask)
    val_ds = FeatureDataset(train_ids[val_idx], feature_dir,
                            train_labels[val_idx], keep_mask=keep_mask)
    test_ds = FeatureDataset(test_ids, feature_dir, test_labels, keep_mask=keep_mask)

    train_loader = DataLoader(train_ds, batch_size=mcfg["batch_size"],
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=mcfg["batch_size"],
                            shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=mcfg["batch_size"],
                             shuffle=False, num_workers=2, pin_memory=True)

    # 모델
    model = FlatAttentionMIL(
        feature_dim=mcfg["feature_dim"],
        num_classes=num_classes,
        classifier_hidden=mcfg["classifier_hidden"],
        classifier_dropout=mcfg["classifier_dropout"],
        attn_normalize=mcfg["attention"],
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model params: {param_count:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=mcfg["lr"])

    # Loss 설정
    if num_classes == 1:
        n_pos = (train_labels[train_idx] == 1).sum()
        n_neg = (train_labels[train_idx] == 0).sum()
        pw = n_neg / max(n_pos, 1)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pw], device=device))
        print(f"  pos_weight: {pw:.2f} (pos={n_pos}, neg={n_neg})")
    else:
        train_cls_labels = train_labels[train_idx]
        classes, counts = np.unique(train_cls_labels, return_counts=True)
        class_weights = 1.0 / counts.astype(float)
        class_weights = class_weights / class_weights.sum() * len(classes)
        weight_tensor = torch.zeros(num_classes, device=device)
        for c, w in zip(classes, class_weights):
            weight_tensor[c] = w
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        print(f"  class_weights: { {int(c): f'{w:.3f}' for c, w in zip(classes, class_weights)} }")

    epochs = cfg.get("_epochs_override") or mcfg["epochs"]
    patience = cfg.get("_patience_override") or mcfg["patience"]
    early_stop = EarlyStopping(patience=patience)
    best_state = None
    best_val_loss = float("inf")

    # 학습 루프
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        n_train = 0
        for feat, label in train_loader:
            feat, label = feat.to(device), label.to(device)
            optimizer.zero_grad()
            logits, _ = model(feat)

            if num_classes == 1:
                loss = criterion(logits.squeeze(-1), label.float())
            else:
                loss = criterion(logits, label)

            loss.backward()
            optimizer.step()
            train_loss += loss.item() * feat.size(0)
            n_train += feat.size(0)
        train_loss /= max(n_train, 1)

        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for feat, label in val_loader:
                feat, label = feat.to(device), label.to(device)
                logits, _ = model(feat)
                if num_classes == 1:
                    loss = criterion(logits.squeeze(-1), label.float())
                else:
                    loss = criterion(logits, label)
                val_loss += loss.item() * feat.size(0)
                n_val += feat.size(0)
        val_loss /= max(n_val, 1)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch+1:3d}: train_loss={train_loss:.4f}, "
                  f"val_loss={val_loss:.4f}, best={best_val_loss:.4f}")

        if early_stop.step(val_loss):
            print(f"  Early stop at epoch {epoch+1}")
            break

    # 모델 저장
    tag = cfg.get("_tag", "")
    task_output_name = f"{task_name}_{tag}" if tag else task_name
    task_dir = os.path.join(cfg["models_dir"], "mil", task_output_name)
    os.makedirs(task_dir, exist_ok=True)
    model_path = os.path.join(task_dir, "best_model.pt")
    torch.save(best_state, model_path)
    print(f"  Saved: {model_path}")

    # --- Test evaluation ---
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    all_scores = []
    all_labels = []
    with torch.no_grad():
        for feat, label in test_loader:
            feat = feat.to(device)
            logits, _ = model(feat)
            if num_classes == 1:
                scores = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
            else:
                scores = torch.softmax(logits, dim=-1).cpu().numpy()
            all_scores.append(scores)
            all_labels.append(label.numpy())

    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)

    results = {"task": task_name, "n_test": len(all_labels)}
    if num_classes == 1:
        metrics = compute_metrics(all_labels, all_scores)
        results.update(metrics)
        print(f"\n  Test Results:")
        print(f"     AUC: {metrics['auc']:.4f}")
        print(f"     Sens@Spec95: {metrics['sens_at_spec95']:.4f}")
    else:
        from sklearn.metrics import accuracy_score, classification_report
        preds = all_scores.argmax(axis=1)
        acc = accuracy_score(all_labels, preds)
        results["accuracy"] = acc
        print(f"\n  Test Results:")
        print(f"     Accuracy: {acc:.4f}")
        print(classification_report(all_labels, preds,
                                     target_names=CANCER_TYPES, digits=3))

    results_dir = os.path.join(cfg["results_dir"], task_output_name)
    os.makedirs(results_dir, exist_ok=True)

    results_path = os.path.join(results_dir, "metrics.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    np.savez(os.path.join(results_dir, "test_scores.npz"),
             sample_ids=test_filt["sample_id"].values,
             scores=all_scores, labels=all_labels)

    print(f"  Results: {results_dir}/")
    return results


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="all",
                        help="Task name or 'all'")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--feature_dir", type=str, default=None,
                        help="Override cfg['feature_dir'] (pilot subset 등)")
    parser.add_argument("--tag", type=str, default="",
                        help="task_name suffix for output dirs "
                             "(e.g. 'pilot200' -> models/mil/binary_colon_pilot200)")
    parser.add_argument("--drop_sex_chr", action="store_true",
                        help="성염색체(chrX/chrY/chrMT) 마커 제거 후 학습.")
    parser.add_argument("--marker_subset", type=str, default="",
                        help="사용할 마커 카테고리 조합 (언더스코어 구분). "
                             "예: 'TH_B' -> in_TH|in_B (2,663개). "
                             "토큰: TH, B, C, E. 기본값: 전체 5,405개.")
    parser.add_argument("--project_root", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override config epochs")
    parser.add_argument("--patience", type=int, default=None,
                        help="Override config early stop patience")
    args = parser.parse_args()

    cfg = load_config(args.project_root)
    if args.feature_dir is not None:
        cfg["feature_dir"] = args.feature_dir
    cfg["_tag"] = args.tag
    cfg["_drop_sex_chr"] = args.drop_sex_chr
    cfg["_marker_subset"] = args.marker_subset
    cfg["_epochs_override"] = args.epochs
    cfg["_patience_override"] = args.patience

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device:      {device}")
    print(f"Feature dir: {cfg['feature_dir']}")
    if args.tag:
        print(f"Tag:         {args.tag}")
    if args.marker_subset:
        print(f"Marker subset: {args.marker_subset}")
    if args.drop_sex_chr:
        print(f"Drop sex chr: ENABLED")

    if args.task == "all":
        tasks = ALL_TASKS
    else:
        tasks = [args.task]

    all_results = []
    for task in tasks:
        result = train_task(task, cfg, device)
        all_results.append(result)

    print(f"\n{'='*60}")
    print("  Summary")
    print(f"{'='*60}")
    for r in all_results:
        task = r["task"]
        if "auc" in r:
            print(f"  {task:20s}: AUC={r['auc']:.4f}, "
                  f"Sens@95={r['sens_at_spec95']:.4f}")
        elif "accuracy" in r:
            print(f"  {task:20s}: Accuracy={r['accuracy']:.4f}")

    summary_path = os.path.join(cfg["results_dir"], "summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n  Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
