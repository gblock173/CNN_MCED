#!/usr/bin/env python3
"""
0_train_bioresnet_too.py — TOO용 BioResNet 학습

C 또는 E 카테고리 마커에 대해 Tumor-only 6-class BioResNet을 학습.
IsCancer BioResNet과 달리:
  - 대상 마커: in_C==True OR in_E==True (4,580개)
  - 학습 샘플: Tumor only (6 cancer types)
  - Loss: CrossEntropyLoss + per-class weight
  - 저장: models/bioresnet_regions_too/checkpoint_{region_name}.pt

Usage:
  python3 0_train_bioresnet_too.py --marker_start 0 --marker_end 100
  python3 0_train_bioresnet_too.py --marker_start 0 --marker_end 4580 --gpu 1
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from model import BioResNet_Slim
from utils import load_config, seed_everything, EarlyStopping, load_split

NUM_CLASSES = 6
# label_multiclass in train.tsv: 0=healthy,1=colon,2=lung,3=liver,4=ovarian,5=gastric,6=pancreas
# For TOO: tumor only → remap 1~6 → 0~5
LABEL_OFFSET = 1


class H5RegionDataset(Dataset):
    def __init__(self, sample_ids, h5_paths, labels, window_id):
        self.sample_ids = sample_ids
        self.h5_paths   = h5_paths
        self.labels      = labels
        self.window_id   = window_id

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        with h5py.File(self.h5_paths[idx], "r") as hf:
            data = hf["data"][self.window_id].astype(np.float32)  # (9,70,1000)
        return torch.from_numpy(data), torch.tensor(self.labels[idx], dtype=torch.long)


def train_one_region(region_name, window_id, tumor_df, cfg, device):
    ckpt_dir  = os.path.join(cfg["models_dir"], "bioresnet_regions_too")
    ckpt_path = os.path.join(ckpt_dir, f"checkpoint_{region_name}.pt")

    if os.path.exists(ckpt_path):
        return "SKIP"

    bcfg = cfg["bioresnet"]
    seed_everything(cfg["seed"])

    sample_ids = tumor_df["sample_id"].values
    h5_paths   = tumor_df["h5_path"].values
    labels     = (tumor_df["label_multiclass"].values - LABEL_OFFSET).astype(int)

    # Per-class weight
    classes, counts = np.unique(labels, return_counts=True)
    class_weights = 1.0 / counts.astype(float)
    class_weights = class_weights / class_weights.sum() * len(classes)
    weight_tensor = torch.zeros(NUM_CLASSES, device=device)
    for c, w in zip(classes, class_weights):
        weight_tensor[c] = w

    sss = StratifiedShuffleSplit(n_splits=1, test_size=bcfg["val_ratio"],
                                 random_state=cfg["seed"])
    train_idx, val_idx = next(sss.split(sample_ids, labels))

    train_ds = H5RegionDataset(sample_ids[train_idx], h5_paths[train_idx],
                               labels[train_idx], window_id)
    val_ds   = H5RegionDataset(sample_ids[val_idx],   h5_paths[val_idx],
                               labels[val_idx],   window_id)

    train_loader = DataLoader(train_ds, batch_size=bcfg["batch_size"],
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=bcfg["batch_size"],
                              shuffle=False, num_workers=2, pin_memory=True)

    model     = BioResNet_Slim(in_channels=bcfg["in_channels"],
                               num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=bcfg["lr"])
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    early_stop  = EarlyStopping(patience=bcfg["patience"])
    best_state  = None
    best_val    = float("inf")

    for epoch in range(bcfg["epochs"]):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                val_loss += criterion(model(data), target).item() * data.size(0)
        val_loss /= len(val_ds)

        if val_loss < best_val:
            best_val   = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if early_stop.step(val_loss):
            break

    if best_state is not None:
        torch.save(best_state, ckpt_path)

    return f"epoch={epoch+1}, val_loss={best_val:.4f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--marker_start", type=int, default=0)
    parser.add_argument("--marker_end",   type=int, default=100)
    parser.add_argument("--gpu",          type=int, default=1)
    parser.add_argument("--project_root", type=str, default=None)
    args = parser.parse_args()

    cfg    = load_config(args.project_root)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    import pandas as pd
    markers = pd.read_csv(cfg["marker_file"], sep="\t")

    # C∪E 마커만
    ce_mask  = markers["in_C"] | markers["in_E"]
    ce_markers = markers[ce_mask].reset_index(drop=True)
    print(f"C∪E markers: {len(ce_markers)} / {len(markers)}")

    end = min(args.marker_end, len(ce_markers))
    print(f"This job: {args.marker_start} ~ {end}")

    # Tumor only train samples
    train_df  = load_split(cfg["split_dir"], "train")
    tumor_df  = train_df[train_df["label_binary"] == 1].reset_index(drop=True)
    print(f"Tumor train samples: {len(tumor_df)}")
    print("  " + str(tumor_df["cancer_type"].value_counts().to_dict()))

    ckpt_dir = os.path.join(cfg["models_dir"], "bioresnet_regions_too")
    os.makedirs(ckpt_dir, exist_ok=True)

    for i in range(args.marker_start, end):
        region_name = ce_markers.iloc[i]["reg"]
        window_id   = ce_markers.iloc[i]["window_id"]
        result = train_one_region(region_name, window_id, tumor_df, cfg, device)
        if (i - args.marker_start) % 50 == 0 or result != "SKIP":
            print(f"  [{i:5d}] {region_name}: {result}")

    print("Done.")


if __name__ == "__main__":
    main()
