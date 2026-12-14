import torch
import torch.nn as nn
import torch.nn.functional as F


class ObjectGraphLayer(nn.Module):
    """Object-level message passing using spatial and motion relationships."""

    def __init__(self, hidden_dim, edge_dim=12):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_attr):
        if edge_index.shape[1] == 0:
            return self.norm(x + self.update(torch.cat([x, torch.zeros_like(x)], dim=1)))

        src, dst = edge_index
        msg_input = torch.cat([x[dst], x[src] - x[dst], edge_attr], dim=1)
        messages = self.message(msg_input)

        aggregated = torch.zeros_like(x)
        aggregated.index_add_(0, dst, messages)

        counts = torch.zeros(x.shape[0], device=x.device)
        counts.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
        aggregated = aggregated / counts.clamp(min=1).unsqueeze(1)

        return self.norm(x + self.update(torch.cat([x, aggregated], dim=1)))


class PAGNNStage2(nn.Module):
    """
    Preliminary object-level spatial graph classifier.
    Physics-aware reflector edges are a planned extension.
    """

    def __init__(self, input_dim=11, hidden_dim=64, num_classes=3, edge_dim=12):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.graph1 = ObjectGraphLayer(hidden_dim, edge_dim)
        self.graph2 = ObjectGraphLayer(hidden_dim, edge_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x, edge_index, edge_attr):
        h = self.encoder(x)
        h = self.graph1(h, edge_index, edge_attr)
        h = self.graph2(h, edge_index, edge_attr)
        return self.classifier(h)
