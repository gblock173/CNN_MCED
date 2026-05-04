#!/usr/bin/env python3
"""
1_extract_features.py — Stage 1: BioResNet feature 추출

각 샘플의 h5 (5405, 9, 70, 1000)에서 학습된 BioResNet checkpoint를 사용해
(N, 256) feature tensor를 추출하여 .pt 파일로 저장.

Modes:
  - Subset / pilot: 200~500 region. 모든 모델을 GPU에 로드 후 sample-major 처리.
  - Full 5,405: --chunked 플래그. region_chunk 개씩 나눠 loading ↔ 샘플 순회.
    (237GB 전체 모델이 GPU 97GB에 들어가지 않기 때문.)

Usage:
  python3 1_extract_features.py --marker_file ... --feature_dir ...      # subset
  python3 1_extract_features.py --chunked --region_chunk 500             # full 5,405
  python3 1_extract_features.py --chunked --split test --gpu 1
"""

import os
import sys
import argparse
import numpy as np
import h5py
import torch
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from model import BioResNet_Slim
from utils import load_config, seed_everything, load_split, load_marker_info


def load_bioresnet_models(marker_df, ckpt_dir, device, in_channels=9, num_classes=1):
    """
    학습된 BioResNet checkpoint를 모두 로드.
    Returns: dict {window_id: model} (eval mode, no grad)
    """
    models = {}
    missing = []
    for _, row in marker_df.iterrows():
        wid = row["window_id"]
        reg = row["reg"]
        ckpt_path = os.path.join(ckpt_dir, f"checkpoint_{reg}.pt")
        if not os.path.exists(ckpt_path):
            missing.append(reg)
            continue
        model = BioResNet_Slim(in_channels=in_channels, num_classes=num_classes)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        model.to(device)
        models[wid] = model

    if missing:
        print(f"⚠️  Missing checkpoints: {len(missing)} / {len(marker_df)}")
        if len(missing) <= 20:
            print(f"   {missing}")
    else:
        print(f"✅ All {len(marker_df)} checkpoints loaded")
    return models


def extract_one_sample(h5_path, models, marker_df, device, batch_size=64):
    """
    1개 샘플의 h5에서 (N_regions, 256) feature tensor 추출.
    checkpoint가 없는 region은 0-vector.

    N_regions = len(marker_df) — full 5405 또는 pilot subset (e.g. 200).
    출력 tensor는 marker_df 행 순서에 맞춰 정렬됨 (window_id 순이 아님).
    Returns: (N_regions, 256) tensor
    """
    n_regions = len(marker_df)
    features = torch.zeros(n_regions, BioResNet_Slim.EMBED_DIM)

    # window_id → marker_df 내 행 인덱스 매핑
    wid_to_idx = {int(wid): i for i, wid in enumerate(marker_df["window_id"].values)}

    with h5py.File(h5_path, "r") as hf:
        data_all = hf["data"]  # (5405, 9, 70, 1000) lazy

        # 배치 단위로 처리 (메모리 효율)
        wids_with_model = sorted(models.keys())
        for batch_start in range(0, len(wids_with_model), batch_size):
            batch_wids = wids_with_model[batch_start:batch_start + batch_size]

            # h5에서 배치 로드 (h5 내부 인덱스는 항상 원본 window_id)
            batch_data = []
            for wid in batch_wids:
                arr = data_all[wid].astype(np.float32)  # (9, 70, 1000)
                batch_data.append(arr)

            batch_tensor = torch.from_numpy(np.stack(batch_data)).to(device)

            # region마다 다른 모델 → 개별 forward
            with torch.no_grad():
                for i, wid in enumerate(batch_wids):
                    emb = models[wid].forward_embed(
                        batch_tensor[i:i+1]
                    )  # (1, 256)
                    features[wid_to_idx[wid]] = emb.cpu().squeeze(0)

    return features


def extract_full_chunked(cfg, marker_df, split_df, feature_dir, device,
                         region_chunk=500, h5_batch=64):
    """
    Full 5,405 region 추출 전용.

    Strategy:
      - region을 region_chunk 개씩 chunk로 나눔 (11 chunk if 5405, chunk=500)
      - 각 chunk: BioResNet 모델 ~500개만 GPU에 로드 (~22GB)
      - chunk 단위로 전체 sample 순회 → 이 chunk 구간 컬럼만 feature 채움
      - 모든 feature 는 RAM 누적 (2156 × 5405 × 256 × 4B ≈ 12GB)
      - 전체 chunk 끝나면 sample별 .pt 저장

    재시작 전략:
      이미 feature_dir 에 .pt 있으면 모두 스킵 (샘플 단위).
      → 처음부터 모두 지우고 새로 시작하는 게 가장 안전.
    """
    n_samples = len(split_df)
    n_regions = len(marker_df)
    in_channels = cfg["bioresnet"]["in_channels"]

    print(f"\n=== Full chunked extract ===")
    print(f"  Samples: {n_samples}, Regions: {n_regions}")
    print(f"  Region chunk: {region_chunk}")
    print(f"  In-RAM feature tensor: "
          f"{n_samples} × {n_regions} × 256 × 4B "
          f"= {n_samples*n_regions*256*4/1e9:.1f} GB")

    all_features = torch.zeros(n_samples, n_regions, BioResNet_Slim.EMBED_DIM,
                               dtype=torch.float32)

    sample_ids = split_df["sample_id"].values
    h5_paths = split_df["h5_path"].values

    n_chunks = (n_regions + region_chunk - 1) // region_chunk

    for chunk_idx in range(n_chunks):
        start = chunk_idx * region_chunk
        end = min(start + region_chunk, n_regions)
        chunk_rows = marker_df.iloc[start:end].reset_index(drop=True)

        print(f"\n--- Chunk {chunk_idx+1}/{n_chunks}: regions {start}..{end-1} ---")
        models = load_bioresnet_models(
            chunk_rows, cfg["bioresnet_ckpt_dir"], device,
            in_channels=in_channels,
            num_classes=cfg.get("_num_classes", 1),
        )
        n_loaded = len(models)
        if n_loaded == 0:
            print(f"  ⚠️  No models in this chunk, skip")
            continue
        print(f"  Models loaded: {n_loaded} / {end-start}")

        for s_idx in tqdm(range(n_samples),
                          desc=f"Chunk {chunk_idx+1}/{n_chunks} samples"):
            h5_path = h5_paths[s_idx]
            if not os.path.exists(h5_path):
                continue  # zero-vector 유지
            # chunk_rows 기준 (chunk_size, 256) 반환
            feat_chunk = extract_one_sample(
                h5_path, models, chunk_rows, device, batch_size=h5_batch,
            )
            all_features[s_idx, start:end] = feat_chunk

        # chunk 모델 해제
        del models
        torch.cuda.empty_cache()

    # sample별 .pt 저장
    os.makedirs(feature_dir, exist_ok=True)
    print(f"\n--- Saving {n_samples} feature files to {feature_dir} ---")
    for s_idx in tqdm(range(n_samples), desc="Saving"):
        out_path = os.path.join(feature_dir, f"{sample_ids[s_idx]}.pt")
        torch.save(all_features[s_idx].clone(), out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="all",
                        choices=["train", "test", "all"],
                        help="어떤 split을 처리할지")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64,
                        help="한 번에 h5에서 읽을 region 수")
    parser.add_argument("--marker_file", type=str, default=None,
                        help="Override cfg['marker_file'] (pilot subset 등)")
    parser.add_argument("--feature_dir", type=str, default=None,
                        help="Override cfg['feature_dir']")
    parser.add_argument("--chunked", action="store_true",
                        help="Full 5,405 region용 chunked 모드 "
                             "(모델이 GPU에 한번에 안 들어갈 때)")
    parser.add_argument("--region_chunk", type=int, default=500,
                        help="chunked 모드에서 한번에 로드할 region 수")
    parser.add_argument("--project_root", type=str, default=None)
    parser.add_argument("--ckpt_dir", type=str, default=None,
                        help="Override cfg['bioresnet_ckpt_dir'] (TOO 모델 등)")
    parser.add_argument("--num_classes", type=int, default=1,
                        help="BioResNet num_classes (1=binary, 6=TOO)")
    args = parser.parse_args()

    cfg = load_config(args.project_root)
    # CLI 오버라이드
    if args.marker_file is not None:
        cfg["marker_file"] = args.marker_file
    if args.feature_dir is not None:
        cfg["feature_dir"] = args.feature_dir
    if args.ckpt_dir is not None:
        cfg["bioresnet_ckpt_dir"] = args.ckpt_dir
    cfg["_num_classes"] = args.num_classes

    seed_everything(cfg["seed"])
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Marker file:  {cfg['marker_file']}")
    print(f"Feature dir:  {cfg['feature_dir']}")

    # 마커 정보 로드
    marker_df = load_marker_info(cfg["marker_file"])
    n_markers = len(marker_df)
    print(f"Markers: {n_markers}")

    # Feature 디렉터리
    feature_dir = cfg["feature_dir"]
    os.makedirs(feature_dir, exist_ok=True)

    # Split 로드
    if args.split == "all":
        splits = ["train", "test"]
    else:
        splits = [args.split]

    # === Chunked mode: full 5,405 region (모델 237GB > GPU 97GB) ===
    if args.chunked:
        print(f"\n=== CHUNKED MODE (region_chunk={args.region_chunk}) ===")
        for split_name in splits:
            split_df = load_split(cfg["split_dir"], split_name)
            print(f"\n--- {split_name}: {len(split_df)} samples ---")
            extract_full_chunked(
                cfg, marker_df, split_df, feature_dir, device,
                region_chunk=args.region_chunk, h5_batch=args.batch_size,
            )
        print("\n✅ Feature extraction complete (chunked)!")
        print(f"   Output: {feature_dir}/")
        return

    # === Subset mode: 모든 모델을 GPU에 한번에 로드 ===
    print("Loading BioResNet checkpoints...")
    models = load_bioresnet_models(
        marker_df, cfg["bioresnet_ckpt_dir"], device,
        in_channels=cfg["bioresnet"]["in_channels"],
        num_classes=cfg.get("_num_classes", 1),
    )
    n_loaded = len(models)
    print(f"Loaded: {n_loaded} / {n_markers}")

    if n_loaded == 0:
        print("❌ No checkpoints found. Run Stage 0 first.")
        sys.exit(1)

    for split_name in splits:
        split_df = load_split(cfg["split_dir"], split_name)
        print(f"\n--- {split_name}: {len(split_df)} samples ---")

        done = 0
        skipped = 0
        for _, row in tqdm(split_df.iterrows(), total=len(split_df),
                           desc=f"Extract [{split_name}]"):
            sample_id = row["sample_id"]
            h5_path = row["h5_path"]
            out_path = os.path.join(feature_dir, f"{sample_id}.pt")

            # 이미 추출된 경우 스킵
            if os.path.exists(out_path):
                skipped += 1
                continue

            if not os.path.exists(h5_path):
                print(f"  ⚠️  h5 not found: {h5_path}")
                continue

            feat = extract_one_sample(
                h5_path, models, marker_df, device,
                batch_size=args.batch_size
            )
            torch.save(feat, out_path)
            done += 1

        print(f"  Done: {done}, Skipped(existing): {skipped}")

    print("\n✅ Feature extraction complete!")
    print(f"   Output: {feature_dir}/")


if __name__ == "__main__":
    main()
