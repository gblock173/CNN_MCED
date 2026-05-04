#!/usr/bin/env python3
"""
3_extract_attention.py — Stage 3: Attention weight 추출

학습된 FlatAttentionMIL 모델로부터 각 샘플의
  - Cancer Score (probability 0~1)
  - Region importance weights (5405,)
를 추출하여 저장.

Output:
  results/{task}/attention/
    {sample_id}_attention.npz  — keys: score, attn_weights, region_names

Usage:
  python3 3_extract_attention.py --task binary_colon
  python3 3_extract_attention.py --task all
  python3 3_extract_attention.py --task binary_colon --split test --top_k 20
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from model import FlatAttentionMIL
from utils import (
    load_config, seed_everything, load_split,
    load_marker_info, filter_task_samples
)

CANCER_TYPES = ["colon", "gastric", "lung", "liver", "ovarian", "pancreas"]
ALL_TASKS = [f"binary_{c}" for c in CANCER_TYPES] + ["binary_pan_cancer", "multiclass"]


def extract_attention_for_task(task_name, cfg, device, split="test", top_k=20):
    """하나의 task에 대해 attention weight 추출."""
    print(f"\n{'='*60}")
    print(f"  Task: {task_name} (split={split})")
    print(f"{'='*60}")

    mcfg = cfg["mil"]

    # 마커 정보
    marker_df = load_marker_info(cfg["marker_file"])

    # keep_idx (sex chromosome 제거용) — train 과 동일 순서 유지 필수
    keep_idx = None
    if cfg.get("_drop_sex_chr", False):
        drop_chr = {"chrX", "chrY", "chrMT"}
        keep_mask = (~marker_df["chr"].isin(drop_chr)).values
        keep_idx_np = np.where(keep_mask)[0]
        n_keep = len(keep_idx_np)
        n_drop = int((~keep_mask).sum())
        drop_by_chr = marker_df.loc[~keep_mask, "chr"].value_counts().to_dict()
        print(f"  🧬 drop_sex_chr: kept {n_keep}/{len(keep_mask)} regions "
              f"(dropped {n_drop}: {drop_by_chr})")
        marker_df = marker_df.iloc[keep_idx_np].reset_index(drop=True)
        keep_idx = torch.as_tensor(keep_idx_np, dtype=torch.long)

    region_names = marker_df["reg"].values

    # Task 샘플 필터링
    split_df = load_split(cfg["split_dir"], split)
    filt_df, label_col, num_classes = filter_task_samples(split_df, task_name)

    # 모델 로드 (tag 있으면 {task}_{tag})
    tag = cfg.get("_tag", "")
    task_output_name = f"{task_name}_{tag}" if tag else task_name
    model_path = os.path.join(cfg["models_dir"], "mil", task_output_name, "best_model.pt")
    if not os.path.exists(model_path):
        print(f"  ❌ Model not found: {model_path}")
        return

    model = FlatAttentionMIL(
        feature_dim=mcfg["feature_dim"],
        num_classes=num_classes,
        classifier_hidden=mcfg["classifier_hidden"],
        classifier_dropout=mcfg["classifier_dropout"],
        attn_normalize=mcfg["attention"],
    )
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # 출력 디렉터리 (tag 있으면 {task}_{tag})
    attn_dir = os.path.join(cfg["results_dir"], task_output_name, "attention")
    os.makedirs(attn_dir, exist_ok=True)

    feature_dir = cfg["feature_dir"]

    # 전체 결과 수집 (summary용)
    summary_rows = []

    for _, row in tqdm(filt_df.iterrows(), total=len(filt_df),
                       desc=f"Attention [{task_name}]"):
        sample_id = row["sample_id"]
        label = row[label_col]
        cancer_type = row["cancer_type"]

        pt_path = os.path.join(feature_dir, f"{sample_id}.pt")
        if not os.path.exists(pt_path):
            continue

        feat = torch.load(pt_path, map_location="cpu", weights_only=True)
        if keep_idx is not None:
            feat = feat.index_select(0, keep_idx)  # (N_kept, 256)
        feat = feat.unsqueeze(0).to(device)  # (1, N, 256)

        with torch.no_grad():
            logits, attn_weights = model(feat)
            # logits: (1, num_classes), attn_weights: (1, 5405, 1)

            if num_classes == 1:
                score = torch.sigmoid(logits).item()
            else:
                probs = torch.softmax(logits, dim=-1).cpu().numpy().squeeze()
                score = probs.max()  # top class probability

            attn = attn_weights.squeeze(0).squeeze(-1).cpu().numpy()  # (5405,)

        # Top-K regions
        top_idx = np.argsort(attn)[::-1][:top_k]
        top_regions = region_names[top_idx]
        top_weights = attn[top_idx]

        # 저장
        np.savez_compressed(
            os.path.join(attn_dir, f"{sample_id}_attention.npz"),
            score=score,
            attn_weights=attn,
            region_names=region_names,
            top_k_idx=top_idx,
            top_k_regions=top_regions,
            top_k_weights=top_weights,
        )

        summary_rows.append({
            "sample_id": sample_id,
            "cancer_type": cancer_type,
            "label": label,
            "score": score,
            "top1_region": top_regions[0],
            "top1_weight": top_weights[0],
            "top5_regions": ";".join(top_regions[:5]),
        })

    # Summary TSV
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(attn_dir, "attention_summary.tsv")
    summary_df.to_csv(summary_path, sep="\t", index=False)
    print(f"  Saved {len(summary_rows)} samples → {attn_dir}/")
    print(f"  Summary: {summary_path}")

    # Top regions 집계 (전체 cancer 샘플에서 자주 등장하는 region)
    if num_classes == 1:
        cancer_rows = [r for r in summary_rows if r["label"] == 1]
    else:
        cancer_rows = summary_rows  # multiclass: 모두 cancer

    if cancer_rows:
        # 평균 attention weight per region (cancer samples)
        all_attn = []
        for r in cancer_rows:
            npz_path = os.path.join(attn_dir,
                                     f"{r['sample_id']}_attention.npz")
            npz = np.load(npz_path)
            all_attn.append(npz["attn_weights"])

        mean_attn = np.mean(all_attn, axis=0)  # (5405,)
        rank_idx = np.argsort(mean_attn)[::-1]

        print(f"\n  📊 Top-{top_k} regions (mean attention, cancer samples):")
        region_summary = []
        for i in range(min(top_k, len(rank_idx))):
            idx = rank_idx[i]
            mrow = marker_df.iloc[idx]
            reg_str = str(region_names[idx]) if not pd.isna(region_names[idx]) else "NA"
            gene_val = mrow.get("Gene", "NA")
            gene_str = str(gene_val) if not pd.isna(gene_val) else "NA"
            label_val = mrow.get("label", "NA")
            label_str = str(label_val) if not pd.isna(label_val) else "NA"
            print(f"    {i+1:3d}. {reg_str:30s} "
                  f"mean_attn={mean_attn[idx]:.6f} "
                  f"gene={gene_str:15s} "
                  f"label={label_str}")
            region_summary.append({
                "rank": i + 1,
                "region": reg_str,
                "window_id": int(idx),
                "mean_attn": float(mean_attn[idx]),
                "gene": gene_str,
                "marker_label": label_str,
                "chr": str(mrow.get("chr", "NA")),
            })

        region_df = pd.DataFrame(region_summary)
        region_path = os.path.join(attn_dir, "top_regions_summary.tsv")
        region_df.to_csv(region_path, sep="\t", index=False)

        # 전체 region mean attention 저장
        np.savez_compressed(
            os.path.join(attn_dir, "mean_attention.npz"),
            mean_attn=mean_attn,
            region_names=region_names,
            rank_idx=rank_idx,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="all")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "test"])
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--feature_dir", type=str, default=None,
                        help="Override cfg['feature_dir']")
    parser.add_argument("--marker_file", type=str, default=None,
                        help="Override cfg['marker_file'] (pilot subset 등)")
    parser.add_argument("--tag", type=str, default="",
                        help="task_name suffix for models/results "
                             "(must match 2_train_mil.py --tag)")
    parser.add_argument("--drop_sex_chr", action="store_true",
                        help="성염색체(chrX/chrY/chrMT) 마커 제거 후 추론. "
                             "train 과 반드시 동일하게 설정.")
    parser.add_argument("--project_root", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.project_root)
    # CLI 오버라이드
    if args.feature_dir is not None:
        cfg["feature_dir"] = args.feature_dir
    if args.marker_file is not None:
        cfg["marker_file"] = args.marker_file
    cfg["_tag"] = args.tag
    cfg["_drop_sex_chr"] = args.drop_sex_chr

    seed_everything(cfg["seed"])
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device:      {device}")
    print(f"Feature dir: {cfg['feature_dir']}")
    print(f"Marker file: {cfg['marker_file']}")
    if args.tag:
        print(f"Tag:         {args.tag}")
    if args.drop_sex_chr:
        print(f"Drop sex chr: ENABLED (chrX+chrY+chrMT removed)")

    if args.task == "all":
        tasks = ALL_TASKS
    else:
        tasks = [args.task]

    for task in tasks:
        extract_attention_for_task(
            task, cfg, device,
            split=args.split, top_k=args.top_k
        )

    print("\n✅ Attention extraction complete!")


if __name__ == "__main__":
    main()
