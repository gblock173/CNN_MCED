#!/usr/bin/env python3
"""
5_diagnose_bioresnet.py — Stage 0 진단 및 Baseline

Purpose:
  1. BioResNet 학습 품질 진단 (val_loss 분포)
  2. Region별 cancer probability 기반 simple baseline (Logistic Regression)
     → MIL 전에 "pipeline 자체가 작동할지" 빠르게 판단

Output:
  results/diagnosis/
    val_loss_hist.png            — val_loss 히스토그램
    val_loss_by_category.png     — B/C/TH/E 카테고리별 분포
    region_quality.tsv           — region별 val_loss 정리
    baseline_results.json        — LR baseline AUC per task
    region_cancer_probs.npz      — (N_samples, 5405) probability matrix

Usage:
  # 학습 중에도 현재까지 완료된 것만으로 진단 가능
  python3 5_diagnose_bioresnet.py

  # baseline 평가도 함께 (BioResNet forward 필요)
  python3 5_diagnose_bioresnet.py --run_baseline --gpu 0
"""

import os
import sys
import re
import glob
import json
import argparse
import numpy as np
import pandas as pd
import h5py
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from model import BioResNet_Slim
from utils import (
    load_config, seed_everything, load_split,
    load_marker_info, filter_task_samples, compute_metrics
)

CANCER_TYPES = ["colon", "gastric", "lung", "liver", "ovarian", "pancreas"]


# ============================================================
# 1. val_loss 파싱
# ============================================================
def parse_val_losses(log_dir):
    """
    logs/bioresnet/*.log 에서 val_loss 파싱.
    각 region별 최종 val_loss를 반환.

    Log 포맷:  [    1] chr1_962603_963603: epoch=58, val_loss=0.9420
               [    0] chr1_933958_934958: SKIP
    """
    pattern = re.compile(
        r"\[\s*(\d+)\]\s+(\S+):\s+epoch=(\d+),\s+val_loss=([\d.]+)"
    )
    records = []
    for log_file in glob.glob(os.path.join(log_dir, "*.log")):
        with open(log_file) as f:
            for line in f:
                m = pattern.search(line)
                if m:
                    records.append({
                        "window_id": int(m.group(1)),
                        "region": m.group(2),
                        "epoch": int(m.group(3)),
                        "val_loss": float(m.group(4)),
                    })
    if not records:
        return pd.DataFrame(columns=["window_id", "region", "epoch", "val_loss"])
    df = pd.DataFrame(records)
    # 같은 region이 여러 번 로그된 경우 마지막 값 사용
    df = df.drop_duplicates(subset="window_id", keep="last")
    return df.sort_values("window_id").reset_index(drop=True)


def compute_random_baseline(pos_frac, pos_weight):
    """
    pos_weight가 있는 BCEWithLogitsLoss에서
    p=0.5 (constant) 예측 모델의 평균 loss = random baseline.

    loss = pos_weight * pos_frac * log(2) + (1-pos_frac) * log(2)
         = log(2) * (pos_weight * pos_frac + 1 - pos_frac)
    """
    return np.log(2) * (pos_weight * pos_frac + 1 - pos_frac)


def plot_val_loss_hist(loss_df, random_baseline, out_path):
    """val_loss 히스토그램."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(loss_df["val_loss"], bins=50, color="steelblue", edgecolor="black")
    ax.axvline(random_baseline, color="red", linestyle="--",
               label=f"random baseline = {random_baseline:.3f}")
    ax.axvline(loss_df["val_loss"].median(), color="green", linestyle="--",
               label=f"median = {loss_df['val_loss'].median():.3f}")
    # 참고 기준선
    ax.axvline(random_baseline * 0.85, color="orange", linestyle=":",
               alpha=0.6, label="weak learning (~15% below random)")
    ax.axvline(random_baseline * 0.60, color="purple", linestyle=":",
               alpha=0.6, label="moderate (~40% below random)")
    ax.set_xlabel("Validation Loss")
    ax.set_ylabel("# Regions")
    ax.set_title(f"BioResNet val_loss distribution (N={len(loss_df)}, "
                 f"random={random_baseline:.3f})")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_val_loss_by_category(loss_df, marker_df, random_baseline, out_path):
    """B/C/TH/E 카테고리별 val_loss 분포."""
    merged = loss_df.merge(
        marker_df[["window_id", "in_B", "in_C", "in_TH", "in_E"]],
        on="window_id", how="left"
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    categories = [("in_B", "B (Vogelstein)"), ("in_C", "C (Roadmap H3K4me3)"),
                  ("in_TH", "TH (Tumor vs Healthy)"), ("in_E", "E (Tissue of Origin)")]

    for ax, (col, title) in zip(axes.flatten(), categories):
        in_cat = merged[merged[col] == True]["val_loss"].values
        out_cat = merged[merged[col] == False]["val_loss"].values
        ax.hist([in_cat, out_cat], bins=30, label=[f"In {title} ({len(in_cat)})",
                                                    f"Out ({len(out_cat)})"],
                alpha=0.6, color=["crimson", "gray"])
        ax.axvline(random_baseline, color="black", linestyle="--", alpha=0.5,
                   label=f"random={random_baseline:.3f}")
        in_median = np.median(in_cat) if len(in_cat) > 0 else np.nan
        ax.axvline(in_median, color="red", linestyle=":", alpha=0.8,
                   label=f"in median={in_median:.3f}")
        ax.set_title(title)
        ax.set_xlabel("val_loss")
        ax.legend(fontsize=7)

    plt.suptitle(f"val_loss by marker category (random baseline={random_baseline:.3f})",
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ============================================================
# 2. Simple baseline: region별 cancer probability
# ============================================================
def compute_region_probs(samples_df, marker_df, models_dict, device, batch_size=64):
    """
    각 샘플 × 각 region에 대해 BioResNet sigmoid(logit) 계산.
    Returns: (N_samples, N_regions) numpy array, -1 = checkpoint 없음
    """
    n_samples = len(samples_df)
    n_regions = len(marker_df)
    probs = np.full((n_samples, n_regions), -1.0, dtype=np.float32)

    wids_with_model = sorted(models_dict.keys())

    for s_idx, (_, row) in enumerate(tqdm(samples_df.iterrows(),
                                           total=n_samples, desc="Sample")):
        h5_path = row["h5_path"]
        if not os.path.exists(h5_path):
            continue

        with h5py.File(h5_path, "r") as hf:
            data_all = hf["data"]

            for batch_start in range(0, len(wids_with_model), batch_size):
                batch_wids = wids_with_model[batch_start:batch_start + batch_size]
                batch_data = [data_all[wid].astype(np.float32) for wid in batch_wids]
                batch_tensor = torch.from_numpy(np.stack(batch_data)).to(device)

                with torch.no_grad():
                    for i, wid in enumerate(batch_wids):
                        logit = models_dict[wid](batch_tensor[i:i+1])
                        probs[s_idx, wid] = torch.sigmoid(logit).item()

    return probs


def run_baseline_evaluation(probs_train, probs_test, train_df, test_df, cfg):
    """
    Region probability matrix 기반 Logistic Regression baseline.
    각 task별 AUC 평가.
    """
    results = {}

    # checkpoint 없는 region은 0.5로 대체 (정보 없음)
    probs_train = np.where(probs_train < 0, 0.5, probs_train)
    probs_test = np.where(probs_test < 0, 0.5, probs_test)

    for cancer in CANCER_TYPES:
        task_name = f"binary_{cancer}"
        train_f, label_col, _ = filter_task_samples(train_df, task_name)
        test_f, _, _ = filter_task_samples(test_df, task_name)

        # train_df/test_df와 동일한 인덱스 필요
        train_mask = train_df["sample_id"].isin(train_f["sample_id"]).values
        test_mask = test_df["sample_id"].isin(test_f["sample_id"]).values

        X_tr = probs_train[train_mask]
        y_tr = train_f[label_col].values
        X_te = probs_test[test_mask]
        y_te = test_f[label_col].values

        # Logistic Regression with L2
        lr = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")
        lr.fit(X_tr, y_tr)
        score_te = lr.predict_proba(X_te)[:, 1]
        metrics = compute_metrics(y_te, score_te)

        # Simple mean probability baseline (no learning)
        mean_score_te = probs_test[test_mask].mean(axis=1)
        mean_metrics = compute_metrics(y_te, mean_score_te)

        results[task_name] = {
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
            "lr_auc": metrics["auc"],
            "lr_sens@95": metrics["sens_at_spec95"],
            "mean_auc": mean_metrics["auc"],  # 단순 평균 probability
        }
        print(f"  {task_name:20s}: LR AUC={metrics['auc']:.4f}, "
              f"mean AUC={mean_metrics['auc']:.4f}, "
              f"n_test={test_mask.sum()}")

    return results


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_baseline", action="store_true",
                        help="BioResNet forward로 probability matrix 계산 (느림)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--project_root", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.project_root)
    seed_everything(cfg["seed"])

    out_dir = os.path.join(cfg["results_dir"], "diagnosis")
    os.makedirs(out_dir, exist_ok=True)

    marker_df = load_marker_info(cfg["marker_file"])
    print(f"Markers: {len(marker_df)}")

    # --- Step 1: val_loss 분석 ---
    log_dir = os.path.join(cfg["project_root"], "logs", "bioresnet")
    print(f"\nParsing logs from: {log_dir}")
    loss_df = parse_val_losses(log_dir)
    print(f"  Parsed: {len(loss_df)} regions with val_loss")

    if len(loss_df) == 0:
        print("  ⚠️  No val_loss found. Exit.")
        return

    # Random baseline 계산 (pos_weight 고려)
    train_df = load_split(cfg["split_dir"], "train")
    n_pos = (train_df["label_binary"] == 1).sum()
    n_neg = (train_df["label_binary"] == 0).sum()
    pos_frac = n_pos / (n_pos + n_neg)
    pos_weight = cfg["bioresnet"]["pos_weight"]
    random_baseline = compute_random_baseline(pos_frac, pos_weight)

    # Threshold (random 대비 비율)
    thr_weak = random_baseline * 0.85        # ~15% below random
    thr_moderate = random_baseline * 0.60    # ~40% below random
    thr_good = random_baseline * 0.40        # ~60% below random

    # 통계
    print(f"\n  📊 val_loss stats:")
    print(f"     median: {loss_df['val_loss'].median():.4f}")
    print(f"     mean:   {loss_df['val_loss'].mean():.4f}")
    print(f"\n  🎯 Random baseline (pos_weight={pos_weight}, pos_frac={pos_frac:.3f}):")
    print(f"     = log(2) × (pos_weight × pos_frac + 1 - pos_frac) = {random_baseline:.4f}")
    print(f"\n  📈 Quality distribution:")
    n_good = (loss_df['val_loss'] < thr_good).sum()
    n_moderate = ((loss_df['val_loss'] >= thr_good) & (loss_df['val_loss'] < thr_moderate)).sum()
    n_weak = ((loss_df['val_loss'] >= thr_moderate) & (loss_df['val_loss'] < thr_weak)).sum()
    n_noise = ((loss_df['val_loss'] >= thr_weak) & (loss_df['val_loss'] < random_baseline)).sum()
    n_worse = (loss_df['val_loss'] >= random_baseline).sum()
    total = len(loss_df)
    print(f"     Good     (<{thr_good:.3f}):      {n_good:5d} ({n_good/total*100:.1f}%)")
    print(f"     Moderate ({thr_good:.3f}~{thr_moderate:.3f}): {n_moderate:5d} ({n_moderate/total*100:.1f}%)")
    print(f"     Weak     ({thr_moderate:.3f}~{thr_weak:.3f}): {n_weak:5d} ({n_weak/total*100:.1f}%)")
    print(f"     Near-random ({thr_weak:.3f}~{random_baseline:.3f}): {n_noise:5d} ({n_noise/total*100:.1f}%)")
    print(f"     Worse than random (≥{random_baseline:.3f}): {n_worse:5d} ({n_worse/total*100:.1f}%)")

    # 저장
    loss_df.to_csv(os.path.join(out_dir, "region_quality.tsv"),
                   sep="\t", index=False)

    plot_val_loss_hist(loss_df, random_baseline,
                       os.path.join(out_dir, "val_loss_hist.png"))
    plot_val_loss_by_category(loss_df, marker_df, random_baseline,
                               os.path.join(out_dir, "val_loss_by_category.png"))
    print(f"  Saved: {out_dir}/val_loss_*.png")

    # --- Step 2: Baseline (optional) ---
    if args.run_baseline:
        print("\n=== Baseline: Region probability → Logistic Regression ===")
        device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")

        # BioResNet 모델 로드 (직접 구현)
        models_dict = {}
        missing = 0
        for _, row in marker_df.iterrows():
            wid = row["window_id"]
            reg = row["reg"]
            ckpt_path = os.path.join(cfg["bioresnet_ckpt_dir"],
                                      f"checkpoint_{reg}.pt")
            if not os.path.exists(ckpt_path):
                missing += 1
                continue
            model = BioResNet_Slim(in_channels=cfg["bioresnet"]["in_channels"])
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            model.to(device)
            models_dict[wid] = model
        print(f"  Loaded: {len(models_dict)} / {len(marker_df)} (missing {missing})")

        train_df = load_split(cfg["split_dir"], "train")
        test_df = load_split(cfg["split_dir"], "test")

        probs_train_path = os.path.join(out_dir, "region_cancer_probs_train.npz")
        probs_test_path = os.path.join(out_dir, "region_cancer_probs_test.npz")

        if os.path.exists(probs_train_path) and os.path.exists(probs_test_path):
            probs_train = np.load(probs_train_path)["probs"]
            probs_test = np.load(probs_test_path)["probs"]
            print(f"  Loaded cached probs")
        else:
            print("  Computing train probs...")
            probs_train = compute_region_probs(train_df, marker_df, models_dict, device)
            np.savez_compressed(probs_train_path, probs=probs_train,
                                sample_ids=train_df["sample_id"].values)

            print("  Computing test probs...")
            probs_test = compute_region_probs(test_df, marker_df, models_dict, device)
            np.savez_compressed(probs_test_path, probs=probs_test,
                                sample_ids=test_df["sample_id"].values)

        # Baseline evaluation
        print("\n--- Per-task baseline AUC ---")
        results = run_baseline_evaluation(probs_train, probs_test,
                                           train_df, test_df, cfg)

        with open(os.path.join(out_dir, "baseline_results.json"), "w") as f:
            json.dump(results, f, indent=2, default=str)

        print(f"\n  Saved: {out_dir}/baseline_results.json")
        print("\n  🎯 해석:")
        print("     LR AUC > 0.75 → feature가 MIL에 충분히 유용할 것")
        print("     LR AUC 0.65~0.75 → MIL이 attention으로 개선 가능")
        print("     LR AUC < 0.60 → feature 품질 문제, 플랜 B 필요")

    print("\n✅ Diagnosis complete!")
    print(f"   Output: {out_dir}/")


if __name__ == "__main__":
    main()
