#!/usr/bin/env python3
"""
7_chrX_sex_boxplot.py — Option A sex-confounder 즉시 검증

chrX_91434362_91435362 (window_id 5348) 마커가 Stage 3 pan-cancer signature 에서
8/8 task top-5 에 올라왔는데, chrX Xq21.3 subject-to-XCI region 이므로
sex confounder 가능성이 매우 높다.

검증 가설:
  - chrX_91434362 의 AMF 분포가 Male vs Female 로 나누면
    cancer/healthy 로 나눴을 때보다 더 선명하게 분리되면 confounder 확증.

처리:
  1. 마커 TSV 에서 window_id (chrX_91434362_91435362) 찾기
  2. Split tsv (train+test, 2,156 샘플) 로드
  3. xlsx 에서 AnalysisID → Sex (1=M, 2=F, 0=Unknown) 매핑
  4. 각 샘플 h5 → [window_id, channels 3(MethP)/4(MethM), :, :] 읽기
     AMF = sum(MethP) / sum(MethP + MethM) — Mask=1 positions 만.
  5. 4-group boxplot: M-healthy / F-healthy / M-cancer / F-cancer
  6. Wilcoxon stats + Cohen's d
  7. 결과: results/diagnosis/chrX_91434362_sex_stratified.{png,tsv}

Usage:
  python3 scripts/7_chrX_sex_boxplot.py
  python3 scripts/7_chrX_sex_boxplot.py --region chrX_91434362_91435362
  python3 scripts/7_chrX_sex_boxplot.py --limit 200     # 빠른 스모크 테스트
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from utils import load_config, load_split, load_marker_info

# 9채널 (CONTEXT.md §4)
CH_MASK = 1
CH_METHP = 3
CH_METHM = 4


def compute_amf_for_window(h5_path, window_id):
    """
    한 샘플 h5에서 window_id 의 AMF (average methylation fraction) 계산.
    AMF = sum(MethP) / sum(MethP + MethM), over positions where Mask>0.
    Returns (amf, n_reads, n_meth_positions).
    """
    with h5py.File(h5_path, "r") as hf:
        # shape per-window: (9, 70, 1000) — channels × reads × positions
        arr = hf["data"][window_id].astype(np.float32)

    mask = arr[CH_MASK]          # (70, 1000)
    methp = arr[CH_METHP]        # (70, 1000)
    methm = arr[CH_METHM]        # (70, 1000)

    methp_sum = float((methp * mask).sum())
    methm_sum = float((methm * mask).sum())
    total = methp_sum + methm_sum
    amf = methp_sum / total if total > 0 else np.nan
    n_reads = int((mask.sum(axis=1) > 0).sum())
    return amf, n_reads, int(mask.sum())


def load_sex_info(xlsx_path):
    """xlsx → {AnalysisID: sex_str}  (robust against int/str/'M'/'F' mix)"""
    df = pd.read_excel(xlsx_path, sheet_name="15Cancer_ARPA")

    def norm(v):
        if pd.isna(v):
            return "Unknown"
        s = str(v).strip().upper()
        if s in ("1", "M", "MALE"):
            return "Male"
        if s in ("2", "F", "FEMALE"):
            return "Female"
        return "Unknown"

    df["sex"] = df["Sex"].apply(norm)
    print(f"  Sex value counts: {df['sex'].value_counts().to_dict()}")
    return dict(zip(df["AnalysisID"].astype(str), df["sex"]))


def cohens_d(x, y):
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    sp2 = ((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2)
    if sp2 == 0:
        return np.nan
    return (np.mean(x) - np.mean(y)) / np.sqrt(sp2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", type=str, default="chrX_91434362_91435362",
                        help="검증할 region reg 이름")
    parser.add_argument("--limit", type=int, default=None,
                        help="디버그: N개 샘플만 처리")
    parser.add_argument("--xlsx", type=str,
                        default="/imbdx/rnd/ALScreen/dev/lovemun/00_sample_info/"
                                "15Cancer_sample_information_2603_ARPA.xlsx")
    parser.add_argument("--project_root", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.project_root)

    # 1. window_id
    marker_df = load_marker_info(cfg["marker_file"])
    row = marker_df[marker_df["reg"] == args.region]
    if len(row) == 0:
        print(f"❌ region {args.region} not found in {cfg['marker_file']}")
        sys.exit(1)
    window_id = int(row.iloc[0]["window_id"])
    gene = row.iloc[0].get("Gene", "NA")
    label = row.iloc[0].get("label", "NA")
    print(f"Region:    {args.region}  (window_id={window_id}, gene={gene}, label={label})")

    # 2. split (train + test)
    tr = load_split(cfg["split_dir"], "train")
    te = load_split(cfg["split_dir"], "test")
    split_df = pd.concat([tr.assign(split="train"), te.assign(split="test")],
                         ignore_index=True)
    print(f"Samples:   {len(split_df)} (train={len(tr)}, test={len(te)})")

    if args.limit:
        split_df = split_df.head(args.limit).copy()
        print(f"  LIMIT applied → {len(split_df)}")

    # 3. sex
    sex_by_id = load_sex_info(args.xlsx)
    print(f"Sex entries: {len(sex_by_id)}")

    # 4. 샘플 순회
    rows = []
    missing_h5, missing_sex = 0, 0
    for _, r in tqdm(split_df.iterrows(), total=len(split_df),
                     desc="AMF"):
        sid = str(r["sample_id"])
        # sample_id 는 {AnalysisID}_{date}_{suffix} 이므로 첫 '_' 앞까지만 join key
        sid_key = sid.split("_")[0]
        h5p = r["h5_path"]
        if not os.path.exists(h5p):
            missing_h5 += 1
            continue
        sex = sex_by_id.get(sid_key, "Unknown")
        if sex == "Unknown":
            missing_sex += 1

        try:
            amf, n_reads, n_mask = compute_amf_for_window(h5p, window_id)
        except Exception as e:
            print(f"  ⚠️  {sid}: {e}")
            continue

        disease = "cancer" if r["cancer_type"] != "healthy" else "healthy"
        rows.append({
            "sample_id": sid,
            "cancer_type": r["cancer_type"],
            "disease": disease,
            "sex": sex,
            "split": r["split"],
            "amf": amf,
            "n_reads": n_reads,
            "n_mask_positions": n_mask,
        })

    print(f"\n  Processed:   {len(rows)} / {len(split_df)}")
    print(f"  Missing h5:  {missing_h5}")
    print(f"  Unknown sex: {missing_sex}")

    df = pd.DataFrame(rows)
    df = df[df["amf"].notna()].copy()
    df = df[df["sex"].isin(["Male", "Female"])].copy()
    df["group"] = df["sex"] + "-" + df["disease"]  # e.g. Male-cancer

    # 5. 출력 디렉토리
    out_dir = os.path.join(cfg["results_dir"], "diagnosis")
    os.makedirs(out_dir, exist_ok=True)
    tsv_path = os.path.join(out_dir, f"{args.region}_sex_stratified.tsv")
    df.to_csv(tsv_path, sep="\t", index=False)
    print(f"\n  TSV:   {tsv_path}")

    # 6. 그룹별 요약
    print("\n  📊 AMF summary per group:")
    grp_summary = df.groupby("group")["amf"].describe()[
        ["count", "mean", "std", "50%"]
    ].rename(columns={"50%": "median"})
    print(grp_summary.to_string())

    # 7. Wilcoxon / Mann-Whitney U
    def mw(a, b, label_a, label_b):
        if len(a) == 0 or len(b) == 0:
            print(f"    {label_a} vs {label_b}: insufficient n")
            return
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        d = cohens_d(a, b)
        print(f"    {label_a:17s} vs {label_b:17s}  "
              f"n={len(a):4d}/{len(b):4d}  "
              f"Δmean={np.mean(a)-np.mean(b):+.4f}  "
              f"U={u:.1f}  p={p:.3e}  d={d:+.3f}")
        return {"a": label_a, "b": label_b, "n_a": len(a), "n_b": len(b),
                "delta_mean": float(np.mean(a) - np.mean(b)),
                "U": float(u), "p": float(p), "cohen_d": float(d)}

    def arr(q):
        return df.query(q)["amf"].values

    print("\n  📐 Sex split (disease 무시):")
    tests = []
    tests.append(mw(arr("sex=='Male'"),   arr("sex=='Female'"),    "Male",   "Female"))

    print("\n  📐 Disease split (sex 무시):")
    tests.append(mw(arr("disease=='cancer'"), arr("disease=='healthy'"), "cancer", "healthy"))

    print("\n  📐 Healthy only, sex split:")
    tests.append(mw(arr("disease=='healthy' and sex=='Male'"),
                    arr("disease=='healthy' and sex=='Female'"),
                    "H-Male", "H-Female"))

    print("\n  📐 Cancer only, sex split:")
    tests.append(mw(arr("disease=='cancer' and sex=='Male'"),
                    arr("disease=='cancer' and sex=='Female'"),
                    "C-Male", "C-Female"))

    print("\n  📐 Male only, disease split:")
    tests.append(mw(arr("sex=='Male' and disease=='cancer'"),
                    arr("sex=='Male' and disease=='healthy'"),
                    "M-cancer", "M-healthy"))

    print("\n  📐 Female only, disease split:")
    tests.append(mw(arr("sex=='Female' and disease=='cancer'"),
                    arr("sex=='Female' and disease=='healthy'"),
                    "F-cancer", "F-healthy"))

    stats_df = pd.DataFrame([t for t in tests if t is not None])
    stats_path = os.path.join(out_dir, f"{args.region}_sex_stratified_stats.tsv")
    stats_df.to_csv(stats_path, sep="\t", index=False)
    print(f"\n  Stats: {stats_path}")

    # 8. 그림
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1 — 2-group (sex only)
    ax = axes[0]
    data_s = [df.query("sex=='Male'")["amf"].values,
              df.query("sex=='Female'")["amf"].values]
    ax.boxplot(data_s, labels=[f"Male\n(n={len(data_s[0])})",
                                f"Female\n(n={len(data_s[1])})"],
               widths=0.55, showmeans=True, meanline=True)
    ax.set_ylabel("AMF")
    ax.set_title(f"By sex only\n{args.region}")
    ax.grid(axis="y", alpha=0.3)

    # Panel 2 — 2-group (disease only)
    ax = axes[1]
    data_d = [df.query("disease=='cancer'")["amf"].values,
              df.query("disease=='healthy'")["amf"].values]
    ax.boxplot(data_d, labels=[f"Cancer\n(n={len(data_d[0])})",
                                f"Healthy\n(n={len(data_d[1])})"],
               widths=0.55, showmeans=True, meanline=True)
    ax.set_title("By disease only")
    ax.grid(axis="y", alpha=0.3)

    # Panel 3 — 4-group (sex × disease)
    ax = axes[2]
    groups_order = ["Male-healthy", "Female-healthy", "Male-cancer", "Female-cancer"]
    data_g = [df[df["group"] == g]["amf"].values for g in groups_order]
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
    bp = ax.boxplot(data_g,
                    labels=[f"{g.replace('-', chr(10))}\n(n={len(d)})"
                            for g, d in zip(groups_order, data_g)],
                    patch_artist=True, widths=0.6, showmeans=True, meanline=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.set_title("By sex × disease")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"{args.region} AMF distribution — sex confounder check",
                 fontsize=12)
    plt.tight_layout()
    png_path = os.path.join(out_dir, f"{args.region}_sex_stratified.png")
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  PNG:   {png_path}")

    # 9. 판정
    sex_p = stats_df.iloc[0]["p"]
    sex_d = abs(stats_df.iloc[0]["cohen_d"])
    dis_p = stats_df.iloc[1]["p"]
    dis_d = abs(stats_df.iloc[1]["cohen_d"])
    print("\n" + "=" * 70)
    print("  🔍 Confounder verdict:")
    print(f"    Sex effect     : |d|={sex_d:.3f}  p={sex_p:.3e}")
    print(f"    Disease effect : |d|={dis_d:.3f}  p={dis_p:.3e}")
    if sex_d > dis_d * 1.5:
        print("    ⚠️  SEX ≫ DISEASE — chrX_91434362 is a sex confounder.")
        print("       Action: Option B — retrain MIL without 107 chrX markers.")
    elif sex_d > dis_d:
        print("    ⚠️  SEX > DISEASE — likely sex-driven.")
    elif dis_d > sex_d * 1.5:
        print("    ✅  DISEASE ≫ SEX — real cancer signal.")
    else:
        print("    ⚖️  mixed — need multivariate check (logistic w/ sex covariate).")
    print("=" * 70)


if __name__ == "__main__":
    main()
