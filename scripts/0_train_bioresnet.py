#!/usr/bin/env python3
"""
0_train_bioresnet.py — Stage 0: Per-region BioResNet 학습

각 region(window)에 대해 독립적인 BioResNet_Slim을 학습하여
cancer(1) vs healthy(0) binary classification을 수행.

Usage:
  # 단일 region (smoke test)
  python3 0_train_bioresnet.py --marker_start 0 --marker_end 1

  # PBS array (100 regions per job)
  python3 0_train_bioresnet.py --marker_start 0 --marker_end 100
"""

import os
import sys
import argparse
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit

# 프로젝트 scripts를 import path에 추가
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from model import BioResNet_Slim
from utils import load_config, seed_everything, EarlyStopping, load_split


# ============================================================
# Dataset: 특정 region의 데이터를 h5에서 로드
# ============================================================
class H5RegionDataset(Dataset):
    """
    특정 window_id에 대해 모든 샘플의 (9, 70, 1000) 데이터를 로드.
    """
    def __init__(self, sample_ids, h5_paths, labels, window_id):
        self.sample_ids = sample_ids
        self.h5_paths = h5_paths
        self.labels = labels
        self.window_id = window_id

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        with h5py.File(self.h5_paths[idx], "r") as hf:
            data = hf["data"][self.window_id].astype(np.float32)  # (9, 70, 1000)
        label = self.labels[idx]
        return torch.from_numpy(data), torch.tensor(label, dtype=torch.float32)


# ============================================================
# 학습 함수
# ============================================================
def train_one_region(region_name, window_id, train_df, cfg, device):
    """단일 region에 대해 BioResNet 학습."""

    ckpt_dir = cfg["bioresnet_ckpt_dir"]
    ckpt_path = os.path.join(ckpt_dir, f"checkpoint_{region_name}.pt")

    # 이미 학습 완료된 경우 스킵
    if os.path.exists(ckpt_path):
        return "SKIP"

    bcfg = cfg["bioresnet"]
    seed_everything(cfg["seed"])

    # ── 데이터 준비 ──
    sample_ids = train_df["sample_id"].values
    h5_paths = train_df["h5_path"].values
    labels = train_df["label_binary"].values

    # Stratified train/val split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=bcfg["val_ratio"],
                                  random_state=cfg["seed"])
    train_idx, val_idx = next(sss.split(sample_ids, labels))

    train_ds = H5RegionDataset(
        sample_ids[train_idx], h5_paths[train_idx], labels[train_idx], window_id)
    val_ds = H5RegionDataset(
        sample_ids[val_idx], h5_paths[val_idx], labels[val_idx], window_id)

    train_loader = DataLoader(train_ds, batch_size=bcfg["batch_size"],
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bcfg["batch_size"],
                            shuffle=False, num_workers=2, pin_memory=True)

    # ── 모델 ──
    model = BioResNet_Slim(in_channels=bcfg["in_channels"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=bcfg["lr"])
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([bcfg["pos_weight"]], device=device))

    early_stop = EarlyStopping(patience=bcfg["patience"])
    best_state = None
    best_val_loss = float("inf")

    # ── 학습 루프 ──
    for epoch in range(bcfg["epochs"]):
        # Train
        model.train()
        train_loss = 0.0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            logit = model(data).squeeze(-1)
            loss = criterion(logit, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * data.size(0)
        train_loss /= len(train_ds)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                logit = model(data).squeeze(-1)
                loss = criterion(logit, target)
                val_loss += loss.item() * data.size(0)
        val_loss /= len(val_ds)

        # Best model 저장
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Early stopping
        if early_stop.step(val_loss):
            break

    # ── 저장 ──
    if best_state is not None:
        torch.save(best_state, ckpt_path)

    return f"epoch={epoch+1}, val_loss={best_val_loss:.4f}"


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--marker_start", type=int, default=0)
    parser.add_argument("--marker_end", type=int, default=1)
    parser.add_argument("--project_root", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.project_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 마커 정보 로드
    import pandas as pd
    markers = pd.read_csv(cfg["marker_file"], sep="\t")
    n_markers = len(markers)
    end = min(args.marker_end, n_markers)
    print(f"Markers: {args.marker_start} ~ {end} (total {n_markers})")

    # Train split 로드
    train_df = load_split(cfg["split_dir"], "train")
    print(f"Train samples: {len(train_df)} "
          f"(healthy={sum(train_df['label_binary']==0)}, "
          f"cancer={sum(train_df['label_binary']==1)})")

    # 디렉터리 생성
    os.makedirs(cfg["bioresnet_ckpt_dir"], exist_ok=True)

    # Per-region 학습
    for i in range(args.marker_start, end):
        region_name = markers.iloc[i]["reg"]
        window_id = markers.iloc[i]["window_id"]
        result = train_one_region(region_name, window_id, train_df, cfg, device)
        print(f"  [{i:5d}] {region_name}: {result}", flush=True)

    print("Done!")


if __name__ == "__main__":
    main()
