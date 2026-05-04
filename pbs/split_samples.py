#!/usr/bin/env python3
"""
샘플 리스트를 N개 청크로 분할 → PBS array job용
"""
import pandas as pd
import math
from pathlib import Path

BASE = Path('/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED')
SAMPLE_LIST = BASE / 'resource/marker_ref_processed/sample_list_cfDNA.tsv'
OUT_DIR = BASE / 'pbs/chunks'
N_CHUNKS = 12

OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SAMPLE_LIST, sep='\t')
print(f"Total samples: {len(df)}")

chunk_size = math.ceil(len(df) / N_CHUNKS)

for i in range(N_CHUNKS):
    chunk = df.iloc[i * chunk_size : (i + 1) * chunk_size]
    out_path = OUT_DIR / f"chunk_{i:02d}.tsv"
    chunk.to_csv(out_path, sep='\t', index=False)
    print(f"  chunk_{i:02d}: {len(chunk)} samples")

print(f"\n{N_CHUNKS} chunks saved to {OUT_DIR}")
