import torch
import torch.nn as nn

from src.models.pagnn_stage1 import (
    EdgeConv,
    normalize_radar_features,
    binary_classification_loss,
    pagnn_stage1_loss,
)


class PAGNNStage1V3(nn.Module):
    """
    PAGNN Stage 1 V3.

    Compared with the original model, V3 includes self-feature
    pathways so that isolated graph nodes retain their own features.

    Inputs:
        features: [N, 4]
        edge_index: [2, E]

    Outputs:
        point_embeddings: [N, hidden_dim]
        target_logits: [N]
        affinity_logits: [E]
    """

    def __init__(self, input_dim=4, hidden_dim=64):
        super().__init__()

        self.edge_conv1 = EdgeConv(input_dim, hidden_dim)
        self.edge_conv2 = EdgeConv(hidden_dim, hidden_dim)

        # Preserve each point's own information independently
        # of whether it has graph neighbours.
        self.self_projection1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        self.self_projection2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        self.fusion_norm1 = nn.LayerNorm(hidden_dim)
        self.fusion_norm2 = nn.LayerNorm(hidden_dim)

        self.target_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.affinity_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, features, edge_index):

        # First graph layer + self-feature pathway.
        graph1 = self.edge_conv1(features, edge_index)
        self1 = self.self_projection1(features)

        h1 = self.fusion_norm1(graph1 + self1)
        h1 = torch.relu(h1)

        # Second graph layer + self-feature pathway.
        graph2 = self.edge_conv2(h1, edge_index)
        self2 = self.self_projection2(h1)

        h2 = self.fusion_norm2(graph2 + self2)
        point_embeddings = torch.relu(h2)

        target_logits = self.target_head(
            point_embeddings
        ).squeeze(-1)

        if edge_index.shape[1] > 0:
            source, destination = edge_index

            pair_features = torch.cat(
                [
                    point_embeddings[source],
                    point_embeddings[destination]
                ],
                dim=1
            )

            affinity_logits = self.affinity_head(
                pair_features
            ).squeeze(-1)

        else:
            affinity_logits = torch.empty(
                (0,),
                dtype=features.dtype,
                device=features.device
            )

        return {
            "point_embeddings": point_embeddings,
            "target_logits": target_logits,
            "affinity_logits": affinity_logits
        }


__all__ = [
    "PAGNNStage1V3",
    "normalize_radar_features",
    "binary_classification_loss",
    "pagnn_stage1_loss",
]
