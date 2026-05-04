#!/usr/bin/env python3
"""
pilot_select_top_regions.py — val_loss 기준 top-K region 선택

Stage 0(BioResNet) 학습 품질이 전반적으로 weak한 상황에서,
"signal이 있는 region만" 골라 MIL을 빠르게 검증하기 위한 헬퍼.

region_quality.tsv (5_diagnose_bioresnet 산출물)에서
val_loss 하위 K개를 뽑아, 원본 marker_file의 subset TSV를 생성.

Usage:
  python3 pilot_select_top_regions.py --k 200
  python3 pilot_select_top_regions.py --max_loss 0.85
  python3 pilot_select_top_regions.py --k 200 --category TH   # TH 한정 top-K

Output:
  resource/marker_ref_processed/marker_pilot_{tag}.tsv
  (+ 화면에 카테고리 분포, val_loss stats 출력)
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from utils import load_config, load_marker_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=200,
                        help="select top-K regions (by ascending val_loss)")
    parser.add_argument("--max_loss", type=float, default=None,
                        help="alternative: val_loss < max_loss (ignores --k)")
    parser.add_argument("--category", type=str, default=None,
                        choices=[None, "B", "C", "TH", "E"],
                        help="restrict to regions IN a specific marker category")
    parser.add_argument("--tag", type=str, default=None,
                        help="output tag (default: top{K} or vl{max_loss})")
    parser.add_argument("--project_root", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.project_root)

    # 1. 로드
    marker_df = load_marker_info(cfg["marker_file"])
    quality_path = os.path.join(cfg["results_dir"], "diagnosis", "region_quality.tsv")
    if not os.path.exists(quality_path):
        print(f"❌ {quality_path} 없음. 먼저 `python3 5_diagnose_bioresnet.py` 실행")
        sys.exit(1)

    q_df = pd.read_csv(quality_path, sep="\t")
    print(f"Quality records: {len(q_df)}")
    print(f"Marker records:  {len(marker_df)}")

    # 2. merge: marker 메타 + val_loss
    merged = marker_df.merge(
        q_df[["window_id", "val_loss"]],
        on="window_id", how="inner"
    )
    print(f"After merge (learned regions): {len(merged)}")

    # 3. 카테고리 필터
    if args.category is not None:
        col = f"in_{args.category}"
        merged = merged[merged[col] == True].copy()
        print(f"After category={args.category} filter: {len(merged)}")
        if len(merged) == 0:
            print("❌ No regions after category filter.")
            sys.exit(1)

    # 4. 선택
    if args.max_loss is not None:
        selected = merged[merged["val_loss"] < args.max_loss].copy()
        tag = args.tag or f"vl{args.max_loss:.2f}".replace(".", "p")
        print(f"Selected by val_loss < {args.max_loss}: {len(selected)}")
    else:
        selected = merged.nsmallest(args.k, "val_loss").copy()
        tag = args.tag or f"top{args.k}"
        print(f"Selected top-{args.k}: {len(selected)}")

    if args.category is not None:
        tag = f"{tag}_{args.category}"

    # 5. 분포 요약
    print(f"\n  val_loss stats (selected):")
    print(f"    min:    {selected['val_loss'].min():.4f}")
    print(f"    median: {selected['val_loss'].median():.4f}")
    print(f"    max:    {selected['val_loss'].max():.4f}")

    print(f"\n  Category distribution:")
    for cat in ["B", "C", "TH", "E"]:
        col = f"in_{cat}"
        n = selected[col].sum() if col in selected.columns else 0
        print(f"    in_{cat:3s}: {n:4d} ({n/len(selected)*100:.1f}%)")

    # 6. 저장 (원본 marker_file 컬럼 그대로 + val_loss)
    orig_cols = [c for c in marker_df.columns]
    out_cols = orig_cols + ["val_loss"]
    out_dir = os.path.dirname(cfg["marker_file"])
    out_path = os.path.join(out_dir, f"marker_pilot_{tag}.tsv")
    # window_id 순서 정렬 (downstream 가정 유지)
    selected = selected.sort_values("window_id").reset_index(drop=True)
    selected[out_cols].to_csv(out_path, sep="\t", index=False)

    print(f"\n✅ Saved: {out_path}")
    print(f"   Use with: --marker_file {out_path}")
    print(f"             --feature_dir .../features_{tag}")
    print(f"             --tag {tag}")


if __name__ == "__main__":
    main()
