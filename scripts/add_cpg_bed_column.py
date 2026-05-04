#!/usr/bin/env python3
"""bam 경로의 /03.bam/ 이전 루트로 CpG bedGraph 경로를 조합해 컬럼만 추가한다. 파일은 열지 않는다."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

MARKER = "/03.bam/"


def cpg_bedgraph_path_from_bam(bam_path: object) -> object:
    if bam_path is None:
        return pd.NA
    if isinstance(bam_path, float) and math.isnan(bam_path):
        return pd.NA
    s = str(bam_path).strip()
    if not s or s.lower() == "nan":
        return pd.NA
    if MARKER not in s:
        return pd.NA
    prefix = s.split(MARKER, 1)[0].rstrip("/")
    sample_dir = Path(prefix).name
    if not sample_dir:
        return pd.NA
    return f"{prefix}/04.methyldackel/{sample_dir}_CpG.bedGraph"


def insert_after(df: pd.DataFrame, after_col: str, new_col: str, values: pd.Series) -> None:
    if new_col in df.columns:
        df.drop(columns=[new_col], inplace=True)
    pos = list(df.columns).index(after_col) + 1
    df.insert(pos, new_col, values)


def main() -> None:
    default_input = Path(
        "/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED/data/"
        "15Cancer_sample_information_2603_ARPA_260407.xlsx"
    )
    parser = argparse.ArgumentParser(description="Add CpG bedGraph path columns from BAM paths.")
    parser.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help="Source xlsx path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output xlsx path (default: overwrite --input).",
    )
    args = parser.parse_args()
    xlsx_path = args.input.expanduser().resolve()
    out_path = (args.output.expanduser().resolve() if args.output else xlsx_path)

    sheets = pd.read_excel(xlsx_path, sheet_name=None, engine="openpyxl")

    for name in ("TumorTissue", "NormalTissue"):
        df = sheets[name]
        insert_after(
            df,
            "bam_path",
            "CpG.bed",
            df["bam_path"].map(cpg_bedgraph_path_from_bam),
        )

    wgms = sheets["WGMS_bam"]
    insert_after(
        wgms,
        "WGMS_20G_bampath",
        "CpG.bed_20G",
        wgms["WGMS_20G_bampath"].map(cpg_bedgraph_path_from_bam),
    )
    insert_after(
        wgms,
        "WGMS_100G_bampath",
        "CpG.bed",
        wgms["WGMS_100G_bampath"].map(cpg_bedgraph_path_from_bam),
    )

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)


if __name__ == "__main__":
    main()
