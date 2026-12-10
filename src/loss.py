import torch
import torch.nn as nn

class MultiQuantilePinballLoss(nn.Module):
    def __init__(self, quantiles=(0.1, 0.5, 0.9)):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total_loss = 0.0
        for i, q in enumerate(self.quantiles):
            errors = target - preds[:, i : i + 1]
            q_loss = torch.maximum(q * errors, (q - 1.0) * errors)
            total_loss = total_loss + q_loss.mean()
        return total_loss / len(self.quantiles)