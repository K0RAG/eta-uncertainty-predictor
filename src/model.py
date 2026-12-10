# src/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ETAQuantileNet(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
        )
        self.head = nn.Linear(32, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.head(self.backbone(x))
        p10 = F.softplus(raw[:, 0:1]) + 0.5  
        p50 = p10 + F.softplus(raw[:, 1:2])
        p90 = p50 + F.softplus(raw[:, 2:3])
        return torch.cat([p10, p50, p90], dim=1)