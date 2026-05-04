#!/usr/bin/env python3
"""
utils.py — 30.CpGI_MCED 공통 유틸리티
"""

import os
import yaml
import random
import numpy as np
import torch
import pandas as pd
from sklearn.metrics import roc_auc_score


# ============================================================
# Config
# ============================================================
def load_config(project_root=None):
    """paths.yaml + train_config.yaml 로드 → dict 반환."""
    if project_root is None:
        project_root = "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED"
    paths_file = os.path.join(project_root, "config", "paths.yaml")
    train_file = os.path.join(project_root, "config", "train_config.yaml")

    with open(paths_file) as f:
        paths = yaml.safe_load(f)
    with open(train_file) as f:
        train_cfg = yaml.safe_load(f)

    cfg = {**paths, **train_cfg}
    cfg["project_root"] = project_root
    return cfg


# ============================================================
# Seed
# ============================================================
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Split data loading
# ============================================================
def load_split(split_dir, split="train"):
    """train.tsv 또는 test.tsv 로드."""
    path = os.path.join(split_dir, f"{split}.tsv")
    return pd.read_csv(path, sep="\t")


def load_marker_info(marker_file):
    """마커 TSV 로드 → DataFrame."""
    return pd.read_csv(marker_file, sep="\t")


def filter_task_samples(df, task):
    """
    Task에 따라 샘플 필터링 + label 컬럼 반환.

    Returns: (filtered_df, label_col, num_classes)
    """
    if task == "binary_pan_cancer":
        # All cancers (760) vs healthy (676)  — 필터 없이 label_binary 사용
        return df.copy(), "label_binary", 1

    elif task.startswith("binary_"):
        cancer = task.replace("binary_", "")
        mask = df["cancer_type"].isin([cancer, "healthy"])
        return df[mask].copy(), "label_binary", 1

    elif task == "multiclass":
        # tumor only (healthy 제외), label_multiclass 1-6 → 0-5
        mask = df["cancer_type"] != "healthy"
        df_filt = df[mask].copy()
        df_filt["label_multiclass_0based"] = df_filt["label_multiclass"] - 1
        return df_filt, "label_multiclass_0based", 6

    elif task == "gastric_subtype":
        # gastric_subtype은 filter_task_samples 대신 load_gastric_subtype 사용
        raise ValueError(
            "gastric_subtype은 filter_task_samples가 아닌 "
            "load_gastric_subtype(split_dir)을 사용하세요."
        )

    else:
        raise ValueError(f"Unknown task: {task}")


def load_gastric_subtype(split_dir):
    """
    Task 3: Gastric subtype 라벨 로드.
    generate_gastric_subtype.py가 먼저 실행되어 있어야 함.

    Returns: (df, "label", 2)
      df columns: sample_id, h5_path, split, subtype, label
      label 0 = Tubular adenocarcinoma (60)
      label 1 = Signet ring cell carcinoma (28)
    """
    path = os.path.join(split_dir, "gastric_subtype.tsv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} 없음. 먼저 `python3 scripts/generate_gastric_subtype.py` 실행."
        )
    df = pd.read_csv(path, sep="\t")
    return df, "label", 2


# ============================================================
# EarlyStopping
# ============================================================
class EarlyStopping:
    """patience 카운트 기반 early stopping."""
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def step(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.should_stop


# ============================================================
# Metrics
# ============================================================
def sensitivity_at_specificity(y_true, y_score, target_spec=0.95):
    """Sensitivity@Specificity95 계산."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    spec = 1 - fpr
    # target_spec 이상인 지점 중 최대 sensitivity
    valid = spec >= target_spec
    if valid.any():
        return tpr[valid].max()
    return 0.0


def compute_metrics(y_true, y_score):
    """AUC + Sensitivity@Spec95 반환."""
    auc = roc_auc_score(y_true, y_score)
    sens = sensitivity_at_specificity(y_true, y_score, target_spec=0.95)
    return {"auc": auc, "sens_at_spec95": sens}


# ============================================================
# H5 data loading helpers
# ============================================================
def load_region_from_h5(h5_path, window_id):
    """
    h5 파일에서 특정 region 로드.
    Returns: np.ndarray shape (9, 70, 1000) float32
    """
    import h5py
    with h5py.File(h5_path, "r") as hf:
        data = hf["data"][window_id].astype(np.float32)  # (9, 70, 1000)
    return data
