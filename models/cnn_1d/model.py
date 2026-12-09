"""Approved raw-acceleration/engineered-feature fusion network."""
import torch
from torch import nn


class HybridCNN(nn.Module):
    def __init__(self, dropout=0.2, *, filters=(16, 32, 64), hidden_units=32):
        super().__init__()
        layers = []
        channels = 3
        for width, kernel in zip(filters, (15, 7, 5), strict=True):
            layers.extend((
                nn.Conv1d(channels, width, kernel, padding=kernel // 2),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ))
            channels = width
        self.deep = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.hidden = nn.Linear(channels + 13, hidden_units)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_units, 1)
        for layer in (*self.deep, self.hidden):
            if isinstance(layer, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    @classmethod
    def from_config(cls, cfg):
        """Rebuild the original network for saved configs that predate architecture settings."""
        if "architecture" not in cfg:
            return cls(cfg["dropout"])
        architecture = cfg["architecture"]
        return cls(cfg["dropout"], filters=architecture["filters"], hidden_units=architecture["hidden_units"])

    def forward(self, acceleration, auxiliary):
        if acceleration.ndim!=3 or acceleration.shape[1]!=3 or auxiliary.shape!=(len(acceleration),13):
            raise ValueError("Expected acceleration (B,3,L), auxiliary (B,13)")
        fused=torch.cat((self.deep(acceleration),auxiliary),dim=1)
        return self.output(self.dropout(torch.relu(self.hidden(fused)))).squeeze(-1)
