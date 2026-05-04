#!/usr/bin/env python3
"""
4_visualize_gradcam.py — Stage 4: GradCAM base-pair level 시각화

Top-K attention region에 대해 BioResNet의 layer3에서 GradCAM을 추출하고
diverging colormap (cancer=빨강, healthy=파랑)으로 시각화.

Output:
  results/{task}/gradcam/
    {sample_id}/
      {region_name}_gradcam.png
      {region_name}_gradcam.npz

Usage:
  python3 4_visualize_gradcam.py --task binary_CRC --sample_id SAMPLE_ID
  python3 4_visualize_gradcam.py --task binary_CRC --top_k 10  # 모든 test cancer 샘플
  python3 4_visualize_gradcam.py --task binary_CRC --top_k 10 --n_samples 5  # cancer 5명만
"""

import os
import sys
import argparse
import numpy as np
import h5py
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from model import BioResNet_Slim
from utils import (
    load_config, seed_everything, load_split,
    load_marker_info, filter_task_samples,
)

# 채널 인덱스
IDX_METHP, IDX_METHM = 3, 4
IDX_SEQA, IDX_SEQT, IDX_SEQG, IDX_SEQC = 5, 6, 7, 8
H, W = 70, 1000

CHANNEL_NAMES = {
    0: "Coord", 1: "Mask", 2: "EndPt",
    3: "MethP", 4: "MethM",
    5: "SeqA", 6: "SeqT", 7: "SeqG", 8: "SeqC",
}


# ============================================================
# GradCAM core
# ============================================================
class GradCAMExtractor:
    """BioResNet layer3에서 GradCAM 추출."""

    def __init__(self, model, device):
        self.model = model.to(device)
        self.device = device
        self.activations = None
        self.gradients = None

        # Hook 등록: layer3 출력
        self.model.base.layer3.register_forward_hook(self._save_activation)
        self.model.base.layer3.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor, target_class="cancer"):
        """
        Diverging GradCAM: cancer logit과 -logit에 대해 각각 CAM 계산.

        Returns:
            cam_cancer: (H, W) cancer 방향 CAM (0~1)
            cam_healthy: (H, W) healthy 방향 CAM (0~1)
            cam_diverging: (H, W) cancer - healthy (-1 ~ +1)
            logit: scalar
        """
        self.model.eval()
        input_tensor = input_tensor.to(self.device).requires_grad_(True)

        # Forward
        logit = self.model(input_tensor).squeeze()  # scalar

        # Cancer direction CAM
        self.model.zero_grad()
        logit.backward(retain_graph=True)
        cam_cancer = self._compute_cam()

        # Healthy direction CAM (negative logit)
        self.model.zero_grad()
        (-logit).backward()
        cam_healthy = self._compute_cam()

        # Diverging: cancer - healthy, normalized to [-1, 1]
        cam_diverging = cam_cancer - cam_healthy
        max_abs = np.abs(cam_diverging).max()
        if max_abs > 0:
            cam_diverging = cam_diverging / max_abs

        return cam_cancer, cam_healthy, cam_diverging, logit.item()

    def _compute_cam(self):
        """GAP(gradients) × activations → ReLU → resize → normalize."""
        grads = self.gradients  # (1, C, h, w)
        acts = self.activations  # (1, C, h, w)

        # Channel weights via GAP of gradients
        weights = grads.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        # Resize to input size
        cam = F.interpolate(cam, size=(H, W), mode="bilinear",
                           align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam


# ============================================================
# Visualization
# ============================================================
def build_methylation_track(arr):
    """
    MethP/MethM 채널에서 methylation track 생성.
    Returns: (H, W) float, +1=methylated, -1=unmethylated, 0=no signal
    """
    methp = arr[IDX_METHP]  # (H, W)
    methm = arr[IDX_METHM]
    track = np.zeros((H, W), dtype=np.float32)
    has_p = methp > 1e-6
    has_m = methm > 1e-6
    track[has_p] = 1.0   # methylated
    track[has_m] = -1.0  # unmethylated
    return track


def get_reference_seq(arr):
    """npy (9, H, W)에서 컬럼별 dominant base → string."""
    seq_a = arr[IDX_SEQA].sum(axis=0)
    seq_t = arr[IDX_SEQT].sum(axis=0)
    seq_g = arr[IDX_SEQG].sum(axis=0)
    seq_c = arr[IDX_SEQC].sum(axis=0)
    stack = np.stack([seq_a, seq_t, seq_g, seq_c], axis=0)
    dom = np.argmax(stack, axis=0)
    bases = np.array(["A", "T", "G", "C"], dtype="U1")
    return "".join(bases[dom])


def find_cpg_positions(ref_str):
    """CG dinucleotide의 C 위치 반환."""
    positions = []
    for i in range(len(ref_str) - 1):
        if ref_str[i] == "C" and ref_str[i+1] == "G":
            positions.append(i)
    return positions


def plot_gradcam(arr, cam_diverging, logit, region_name, sample_id,
                 out_path, score=None):
    """
    Multi-track GradCAM 시각화:
    1. Diverging GradCAM heatmap (seismic: 빨강=cancer, 파랑=healthy)
    2. Read coverage (Mask 채널)
    3. Methylation track
    4. CpG positions
    """
    fig = plt.figure(figsize=(20, 8))
    gs = GridSpec(4, 1, height_ratios=[4, 1, 1, 0.5], hspace=0.05)

    # Title
    title = f"{region_name} | {sample_id}"
    if score is not None:
        title += f" | Cancer Score: {score:.3f}"
    title += f" | Logit: {logit:.3f}"
    fig.suptitle(title, fontsize=12, fontweight="bold")

    # 1. Diverging GradCAM
    ax1 = fig.add_subplot(gs[0])
    norm = mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    im = ax1.imshow(cam_diverging, aspect="auto", cmap="seismic", norm=norm)
    ax1.set_ylabel("Reads")
    ax1.set_xticks([])
    plt.colorbar(im, ax=ax1, fraction=0.02, pad=0.01,
                 label="← Healthy | Cancer →")

    # 2. Read coverage (Mask channel sum per column)
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    mask_col_sum = arr[1].sum(axis=0)  # Mask channel, sum over reads
    ax2.fill_between(range(W), mask_col_sum, alpha=0.5, color="gray")
    ax2.set_ylabel("Coverage")
    ax2.set_xticks([])
    ax2.set_xlim(0, W)

    # 3. Methylation track
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    meth_track = build_methylation_track(arr)
    meth_col = meth_track.sum(axis=0)  # sum over reads
    pos_meth = np.clip(meth_col, 0, None)
    neg_meth = np.clip(meth_col, None, 0)
    ax3.fill_between(range(W), pos_meth, alpha=0.6, color="orange",
                     label="Methylated")
    ax3.fill_between(range(W), neg_meth, alpha=0.6, color="black",
                     label="Unmethylated")
    ax3.axhline(0, color="gray", linewidth=0.5)
    ax3.set_ylabel("Methyl")
    ax3.set_xticks([])
    ax3.set_xlim(0, W)
    ax3.legend(loc="upper right", fontsize=7)

    # 4. CpG positions
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    ref_str = get_reference_seq(arr)
    cpg_pos = find_cpg_positions(ref_str)
    cpg_mask = np.zeros(W)
    for p in cpg_pos:
        cpg_mask[p] = 1
    ax4.fill_between(range(W), cpg_mask, color="green", alpha=0.7)
    ax4.set_ylabel("CpG")
    ax4.set_xlabel("Base pair position")
    ax4.set_xlim(0, W)
    ax4.set_ylim(0, 1.2)
    ax4.set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Main logic
# ============================================================
def process_one_sample(sample_id, h5_path, top_regions, top_wids,
                       marker_df, ckpt_dir, device, out_dir,
                       score=None, in_channels=9):
    """1 샘플의 top-K region에 대해 GradCAM 추출 + 시각화."""

    sample_dir = os.path.join(out_dir, sample_id)
    os.makedirs(sample_dir, exist_ok=True)

    with h5py.File(h5_path, "r") as hf:
        for region_name, wid in zip(top_regions, top_wids):
            png_path = os.path.join(sample_dir, f"{region_name}_gradcam.png")
            if os.path.exists(png_path):
                continue

            # BioResNet 로드
            ckpt_path = os.path.join(ckpt_dir, f"checkpoint_{region_name}.pt")
            if not os.path.exists(ckpt_path):
                continue

            model = BioResNet_Slim(in_channels=in_channels)
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)

            extractor = GradCAMExtractor(model, device)

            # 데이터 로드
            arr = hf["data"][wid].astype(np.float32)  # (9, 70, 1000)
            input_tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, 9, 70, 1000)

            # GradCAM
            cam_cancer, cam_healthy, cam_diverging, logit = extractor(input_tensor)

            # 시각화
            plot_gradcam(arr, cam_diverging, logit, region_name, sample_id,
                        png_path, score=score)

            # CAM 데이터 저장
            np.savez_compressed(
                os.path.join(sample_dir, f"{region_name}_gradcam.npz"),
                cam_cancer=cam_cancer,
                cam_healthy=cam_healthy,
                cam_diverging=cam_diverging,
                logit=logit,
            )

            # 모델 메모리 해제
            del model, extractor
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True,
                        help="Task name (e.g., binary_colon)")
    parser.add_argument("--sample_id", type=str, default=None,
                        help="특정 샘플만 처리")
    parser.add_argument("--top_k", type=int, default=10,
                        help="Top-K attention regions")
    parser.add_argument("--n_samples", type=int, default=None,
                        help="처리할 cancer 샘플 수 (None=all)")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--marker_file", type=str, default=None,
                        help="Override cfg['marker_file'] (pilot subset 등)")
    parser.add_argument("--tag", type=str, default="",
                        help="task_name suffix (must match 2_train_mil.py/3_extract_attention.py --tag)")
    parser.add_argument("--project_root", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.project_root)
    if args.marker_file is not None:
        cfg["marker_file"] = args.marker_file

    seed_everything(cfg["seed"])
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device:      {device}")
    print(f"Marker file: {cfg['marker_file']}")
    if args.tag:
        print(f"Tag:         {args.tag}")

    # task_name 경로 (tag 붙은 경우 models/mil/{task}_{tag})
    task_output_name = f"{args.task}_{args.tag}" if args.tag else args.task

    marker_df = load_marker_info(cfg["marker_file"])

    # Attention 결과 로드 (3_extract_attention.py 결과)
    attn_dir = os.path.join(cfg["results_dir"], task_output_name, "attention")
    mean_attn_path = os.path.join(attn_dir, "mean_attention.npz")

    if os.path.exists(mean_attn_path):
        # 전체 평균 attention 기반 Top-K
        mean_data = np.load(mean_attn_path)
        rank_idx = mean_data["rank_idx"][:args.top_k]
        top_regions = mean_data["region_names"][rank_idx]
        top_wids = rank_idx
        print(f"Using mean attention top-{args.top_k} regions")
    else:
        print(f"⚠️  mean_attention.npz not found. Run 3_extract_attention.py first.")
        print(f"   Falling back to first {args.top_k} regions.")
        top_wids = np.arange(args.top_k)
        top_regions = marker_df["reg"].values[:args.top_k]

    print(f"Top regions: {list(top_regions[:5])} ...")

    # 샘플 목록
    split_df = load_split(cfg["split_dir"], args.split)
    _, label_col, num_classes = filter_task_samples(split_df, args.task)
    filt_df, _, _ = filter_task_samples(split_df, args.task)

    out_dir = os.path.join(cfg["results_dir"], task_output_name, "gradcam")
    os.makedirs(out_dir, exist_ok=True)

    if args.sample_id:
        # 특정 샘플만
        row = filt_df[filt_df["sample_id"] == args.sample_id]
        if len(row) == 0:
            print(f"❌ sample_id not found: {args.sample_id}")
            sys.exit(1)
        row = row.iloc[0]

        # 개별 attention에서 score 로드
        npz_path = os.path.join(attn_dir, f"{args.sample_id}_attention.npz")
        score = None
        sample_top_regions = top_regions
        sample_top_wids = top_wids
        if os.path.exists(npz_path):
            npz = np.load(npz_path)
            score = float(npz["score"])
            # 개별 샘플의 Top-K 사용
            sample_top_wids = npz["top_k_idx"][:args.top_k]
            sample_top_regions = npz["top_k_regions"][:args.top_k]

        print(f"Processing {args.sample_id} (score={score})")
        process_one_sample(
            args.sample_id, row["h5_path"],
            sample_top_regions, sample_top_wids,
            marker_df, cfg["bioresnet_ckpt_dir"], device, out_dir,
            score=score, in_channels=cfg["bioresnet"]["in_channels"]
        )
    else:
        # Cancer 샘플 처리
        if num_classes == 1:
            cancer_df = filt_df[filt_df[label_col] == 1]
        else:
            cancer_df = filt_df

        if args.n_samples:
            cancer_df = cancer_df.head(args.n_samples)

        print(f"Processing {len(cancer_df)} samples...")

        from tqdm import tqdm
        for _, row in tqdm(cancer_df.iterrows(), total=len(cancer_df)):
            sid = row["sample_id"]

            # 개별 attention 로드
            npz_path = os.path.join(attn_dir, f"{sid}_attention.npz")
            score = None
            sample_top_regions = top_regions
            sample_top_wids = top_wids
            if os.path.exists(npz_path):
                npz = np.load(npz_path)
                score = float(npz["score"])
                sample_top_wids = npz["top_k_idx"][:args.top_k]
                sample_top_regions = npz["top_k_regions"][:args.top_k]

            process_one_sample(
                sid, row["h5_path"],
                sample_top_regions, sample_top_wids,
                marker_df, cfg["bioresnet_ckpt_dir"], device, out_dir,
                score=score, in_channels=cfg["bioresnet"]["in_channels"]
            )

    print(f"\n✅ GradCAM visualization complete!")
    print(f"   Output: {out_dir}/")


if __name__ == "__main__":
    main()
