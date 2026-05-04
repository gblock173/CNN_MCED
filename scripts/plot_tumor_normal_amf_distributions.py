#!/usr/bin/env python3
"""
암종별 Tumor vs Normal AMF 분포 시각화.

입력:
  - resource/marker_ref_processed/amf_tumor_matrix.pkl
  - resource/marker_ref_processed/amf_normal_matrix.pkl
  - data/15Cancer_sample_information_2603_ARPA_260407.xlsx (TumorTissue / NormalTissue)

출력 (기본):
  - results/marker_set_stats/D_tumor_normal_amf_dist_per_sample_mean.png
      각 암종 패널: 샘플당 모든 CpG island에 대한 nanmean AMF 히스토그램 (Tumor vs Normal)
  - results/marker_set_stats/D_tumor_normal_amf_dist_pooled_subsample.png (선택)
      암종별 Tumor/Normal에서 유효 AMF 값을 무작위 부분 샘플링하여 KDE/히스토그램

build_marker_set_step1_DE.py 와 동일한 Excel 필터·샘플 순서를 사용해야 행렬 행이 맞습니다.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path("/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED")
DEFAULT_EXCEL = BASE / "data/15Cancer_sample_information_2603_ARPA_260407.xlsx"
DEFAULT_REF = BASE / "resource/marker_ref_processed"
DEFAULT_RESULTS = BASE / "results/marker_set_stats"
TARGET_CANCERS = ["colon", "lung", "liver", "gastric", "ovarian", "pancreas"]


def load_sample_info(excel_path: Path, target_cancers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    tumor_df = pd.read_excel(excel_path, sheet_name="TumorTissue")
    normal_df = pd.read_excel(excel_path, sheet_name="NormalTissue")
    tumor_df = tumor_df[
        tumor_df["tumor_type"].isin(target_cancers) & tumor_df["bedgraph_exists"].fillna(False)
    ].copy()
    normal_df = normal_df[
        normal_df["tumor_type"].isin(target_cancers) & normal_df["bedgraph_exists"].fillna(False)
    ].copy()
    return tumor_df, normal_df


def per_sample_mean_amf(amf_matrix: np.ndarray) -> np.ndarray:
    """행: 샘플, 열: island — 샘플별 nanmean."""
    return np.nanmean(amf_matrix, axis=1)


def plot_per_sample_mean_grid(
    tumor_amf: np.ndarray,
    normal_amf: np.ndarray,
    tumor_df: pd.DataFrame,
    normal_df: pd.DataFrame,
    cancers: list[str],
    out_path: Path,
    n_bins: int,
) -> None:
    n = len(cancers)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    for idx, cancer in enumerate(cancers):
        ax = axes_flat[idx]
        t_mask = (tumor_df["tumor_type"] == cancer).values
        n_mask = (normal_df["tumor_type"] == cancer).values
        t_vals = per_sample_mean_amf(tumor_amf[t_mask])
        n_vals = per_sample_mean_amf(normal_amf[n_mask])
        t_vals = t_vals[~np.isnan(t_vals)]
        n_vals = n_vals[~np.isnan(n_vals)]

        ax.hist(
            t_vals,
            bins=bin_edges,
            density=True,
            alpha=0.55,
            color="#c51b7d",
            label=f"Tumor (n={len(t_vals)})",
            edgecolor="none",
        )
        ax.hist(
            n_vals,
            bins=bin_edges,
            density=True,
            alpha=0.55,
            color="#2c7bb6",
            label=f"Normal (n={len(n_vals)})",
            edgecolor="none",
        )
        ax.set_title(f"{cancer}", fontsize=11)
        ax.set_xlabel("Mean AMF (per sample)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_xlim(0.0, 1.0)

    fig.suptitle("Tumor vs Normal: per-sample mean AMF across all CpG islands", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"저장: {out_path}")


def pooled_subsample(
    amf_block: np.ndarray,
    rng: np.random.Generator,
    max_points: int,
) -> np.ndarray:
    flat = amf_block.ravel()
    valid = flat[~np.isnan(flat)]
    if valid.size <= max_points:
        return valid
    choice = rng.choice(valid.size, size=max_points, replace=False)
    return valid[choice]


def plot_pooled_subsample(
    tumor_amf: np.ndarray,
    normal_amf: np.ndarray,
    tumor_df: pd.DataFrame,
    normal_df: pd.DataFrame,
    cancers: list[str],
    out_path: Path,
    max_points: int,
    seed: int,
    n_bins: int,
) -> None:
    rng = np.random.default_rng(seed)
    n = len(cancers)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat[n:]:
        ax.set_visible(False)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    for idx, cancer in enumerate(cancers):
        ax = axes_flat[idx]
        t_mask = (tumor_df["tumor_type"] == cancer).values
        n_mask = (normal_df["tumor_type"] == cancer).values
        t_block = tumor_amf[t_mask]
        n_block = normal_amf[n_mask]
        if t_block.size == 0 or n_block.size == 0:
            ax.set_title(f"{cancer} (no data)")
            continue
        t_samp = pooled_subsample(t_block, rng, max_points)
        n_samp = pooled_subsample(n_block, rng, max_points)

        ax.hist(
            t_samp,
            bins=bin_edges,
            density=True,
            alpha=0.55,
            color="#c51b7d",
            label=f"Tumor obs (n={len(t_samp)})",
            edgecolor="none",
        )
        ax.hist(
            n_samp,
            bins=bin_edges,
            density=True,
            alpha=0.55,
            color="#2c7bb6",
            label=f"Normal obs (n={len(n_samp)})",
            edgecolor="none",
        )
        ax.set_title(f"{cancer}", fontsize=11)
        ax.set_xlabel("AMF (island × sample, subsampled)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_xlim(0.0, 1.0)

    fig.suptitle(
        f"Tumor vs Normal: pooled AMF subsample (≤{max_points} points / group)",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"저장: {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot tumor vs normal AMF distributions by cancer type.")
    p.add_argument("--excel", type=Path, default=DEFAULT_EXCEL)
    p.add_argument("--ref_dir", type=Path, default=DEFAULT_REF)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--tumor_pkl", type=Path, default=None, help="기본: ref_dir/amf_tumor_matrix.pkl")
    p.add_argument("--normal_pkl", type=Path, default=None, help="기본: ref_dir/amf_normal_matrix.pkl")
    p.add_argument("--bins", type=int, default=40)
    p.add_argument(
        "--pooled",
        action="store_true",
        help="부분 샘플링된 island×sample AMF 분포 PNG 추가 저장",
    )
    p.add_argument("--pooled_max", type=int, default=200_000)
    p.add_argument("--pooled_seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    tumor_pkl = args.tumor_pkl or (args.ref_dir / "amf_tumor_matrix.pkl")
    normal_pkl = args.normal_pkl or (args.ref_dir / "amf_normal_matrix.pkl")

    if not tumor_pkl.is_file():
        print(f"없음: {tumor_pkl}", file=sys.stderr)
        return 1
    if not normal_pkl.is_file():
        print(f"없음: {normal_pkl}", file=sys.stderr)
        return 1
    if not args.excel.is_file():
        print(f"없음: {args.excel}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)

    tumor_df, normal_df = load_sample_info(args.excel, TARGET_CANCERS)

    with open(tumor_pkl, "rb") as f:
        tumor_amf = pickle.load(f)
    with open(normal_pkl, "rb") as f:
        normal_amf = pickle.load(f)

    assert isinstance(tumor_amf, np.ndarray) and isinstance(normal_amf, np.ndarray)
    if tumor_amf.shape[0] != len(tumor_df):
        print(
            f"행 개수 불일치: tumor matrix {tumor_amf.shape[0]} vs tumor_df {len(tumor_df)}. "
            "Excel/필터가 Step1 DE 실행 때와 같아야 합니다.",
            file=sys.stderr,
        )
        return 1
    if normal_amf.shape[0] != len(normal_df):
        print(
            f"행 개수 불일치: normal matrix {normal_amf.shape[0]} vs normal_df {len(normal_df)}.",
            file=sys.stderr,
        )
        return 1

    out_main = args.out_dir / "D_tumor_normal_amf_dist_per_sample_mean.png"
    plot_per_sample_mean_grid(
        tumor_amf,
        normal_amf,
        tumor_df,
        normal_df,
        TARGET_CANCERS,
        out_main,
        n_bins=args.bins,
    )

    if args.pooled:
        out_pool = args.out_dir / "D_tumor_normal_amf_dist_pooled_subsample.png"
        plot_pooled_subsample(
            tumor_amf,
            normal_amf,
            tumor_df,
            normal_df,
            TARGET_CANCERS,
            out_pool,
            max_points=args.pooled_max,
            seed=args.pooled_seed,
            n_bins=args.bins,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
