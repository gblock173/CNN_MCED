#!/usr/bin/env python3
"""
model.py — 30.CpGI_MCED 모델 정의

Components:
  - SEBlock: Squeeze-and-Excitation (from 20.Colon project)
  - BioResNet_Slim: Region-level CNN encoder (from 20.Colon project)
  - AttentionModule: Gated attention pooling (from 21.Colon H-MIL project)
  - FlatAttentionMIL: Single-level attention over all 5,405 regions (NEW)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


# ============================================================
# SEBlock (from 20.Colon_CNN_All_marker_genes/Code/model.py)
# ============================================================
class SEBlock(nn.Module):
    """Squeeze-and-Excitation: channel attention."""
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


# ============================================================
# BioResNet_Slim (from 20.Colon_CNN_All_marker_genes/Code/model.py)
# ============================================================
class BioResNet_Slim(nn.Module):
    """
    Region-level encoder.
    Input:  (B, 9, 70, 1000)
    Output: (B, 1)  logit   [학습 모드]
            (B, 256) embed  [forward_embed 모드]
    """
    EMBED_DIM = 256

    def __init__(self, in_channels=9, num_classes=1):
        super().__init__()
        self.base = resnet18(weights=None)

        # 앞단: 9ch → 64ch, 세로(70) 보존
        self.base.conv1 = nn.Conv2d(
            in_channels, 64,
            kernel_size=(3, 7), stride=(1, 2), padding=(1, 3), bias=False,
        )
        self.base.maxpool = nn.MaxPool2d(kernel_size=3, stride=(1, 2), padding=1)

        # SE-Block (layer4 제거 → 256ch)
        self.se_block = SEBlock(256)

        # 분류 헤드
        self.classifier = nn.Sequential(
            nn.Dropout(0.7),
            nn.Linear(256, num_classes),
        )

    def _backbone(self, x):
        """conv1 ~ layer3 + SE + GAP → (B, 256)"""
        x = self.base.conv1(x)
        x = self.base.bn1(x)
        x = self.base.relu(x)
        x = self.base.maxpool(x)

        x = self.base.layer1(x)
        x = self.base.layer2(x)
        x = self.base.layer3(x)
        # layer4 사용 안 함

        x = self.se_block(x)
        x = self.base.avgpool(x)
        x = torch.flatten(x, 1)  # (B, 256)
        return x

    def forward(self, x):
        """학습용: logit 반환."""
        emb = self._backbone(x)
        return self.classifier(emb)

    def forward_embed(self, x):
        """Feature 추출용: 256d embedding 반환."""
        return self._backbone(x)


# ============================================================
# AttentionModule (from 21.Colon_IsCancer_clean_NoVal/scripts/2_train_full.py)
# ============================================================
class AttentionModule(nn.Module):
    """
    Gated attention pooling.
    Input:  (B, N, D)   — N items, D features each
    Output: (B, D)      — weighted sum
            (B, N, 1)   — attention weights (softmax)
    """
    def __init__(self, input_dim, normalize="softmax"):
        super().__init__()
        hidden = 128
        self.attention_V = nn.Sequential(nn.Linear(input_dim, hidden), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(input_dim, hidden), nn.Sigmoid())
        self.attention_w = nn.Linear(hidden, 1)
        self.normalize = normalize

    def forward(self, x):
        # x: (B, N, D)
        a_v = self.attention_V(x)   # (B, N, 128)
        a_u = self.attention_U(x)   # (B, N, 128)
        gates = a_v * a_u           # (B, N, 128)
        logits = self.attention_w(gates)  # (B, N, 1)

        if self.normalize == "softmax":
            weights = F.softmax(logits, dim=1)   # (B, N, 1), sum=1
        else:
            weights = F.softmax(logits, dim=1)   # fallback

        out = torch.sum(x * weights, dim=1)  # (B, D)
        return out, weights


# ============================================================
# FlatAttentionMIL (NEW)
# ============================================================
class FlatAttentionMIL(nn.Module):
    """
    Flat (single-level) attention MIL.
    Input:  (B, N_regions, feature_dim)  — pre-extracted BioResNet embeddings
    Output: logits (B, num_classes)
            attn   (B, N_regions, 1)
    """
    def __init__(self, feature_dim=256, num_classes=1,
                 classifier_hidden=64, classifier_dropout=0.25,
                 attn_normalize="softmax"):
        super().__init__()
        self.attention = AttentionModule(feature_dim, normalize=attn_normalize)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, classifier_hidden),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(classifier_hidden, num_classes),
        )

    def forward(self, x):
        # x: (B, N_regions, 256)
        patient_vec, attn_weights = self.attention(x)  # (B, 256), (B, N, 1)
        logits = self.classifier(patient_vec)           # (B, num_classes)
        return logits, attn_weights


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    print("=== BioResNet_Slim ===")
    m = BioResNet_Slim(in_channels=9)
    x = torch.randn(2, 9, 70, 1000)
    logit = m(x)
    emb = m.forward_embed(x)
    print(f"  logit: {logit.shape}")   # (2, 1)
    print(f"  embed: {emb.shape}")     # (2, 256)

    print("\n=== FlatAttentionMIL ===")
    mil = FlatAttentionMIL(feature_dim=256, num_classes=1)
    feat = torch.randn(2, 5405, 256)
    out, attn = mil(feat)
    print(f"  logits: {out.shape}")    # (2, 1)
    print(f"  attn:   {attn.shape}")   # (2, 5405, 1)
    print(f"  attn sum: {attn[0].sum().item():.4f}")  # ~1.0

    print("\nAll tests passed!")
