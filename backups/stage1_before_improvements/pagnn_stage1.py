import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeConv(nn.Module):

    def __init__(self, input_dim, output_dim):

        super().__init__()

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),

            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU()
        )

    def forward(self, x, edge_index):

        n = x.shape[0]

        if edge_index.shape[1] == 0:
            return torch.zeros(
                (n, self.edge_mlp[0].out_features),
                dtype=x.dtype,
                device=x.device
            )

        source = edge_index[0]
        destination = edge_index[1]

        central_features = x[destination]
        neighbour_difference = x[source] - x[destination]

        edge_features = torch.cat(
            [central_features, neighbour_difference],
            dim=1
        )

        messages = self.edge_mlp(edge_features)

        output_dim = messages.shape[1]

        aggregated = torch.full(
            (n, output_dim),
            float("-inf"),
            dtype=messages.dtype,
            device=messages.device
        )

        index = destination.unsqueeze(1).expand(-1, output_dim)

        # Out-of-place scatter reduction preserves the autograd graph.
        aggregated = aggregated.scatter_reduce(
            0,
            index,
            messages,
            reduce="amax",
            include_self=True
        )

        # Nodes without incoming messages receive a zero feature vector.
        aggregated = torch.where(
            torch.isfinite(aggregated),
            aggregated,
            torch.zeros_like(aggregated)
        )

        return aggregated


class PAGNNStage1(nn.Module):

    """
    PAGNN Stage 1.

    Inputs:
        Radar point features [N, 4]
        Graph edges [2, E]

    Outputs:
        point_embeddings [N, hidden_dim]
        target_logits [N]
        affinity_logits [E]
    """

    def __init__(self, input_dim=4, hidden_dim=64):

        super().__init__()

        self.edge_conv1 = EdgeConv(
            input_dim,
            hidden_dim
        )

        self.edge_conv2 = EdgeConv(
            hidden_dim,
            hidden_dim
        )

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

        h1 = self.edge_conv1(
            features,
            edge_index
        )

        h2 = self.edge_conv2(
            h1,
            edge_index
        )

        point_embeddings = h2

        target_logits = self.target_head(
            point_embeddings
        ).squeeze(-1)

        if edge_index.shape[1] > 0:

            source = edge_index[0]
            destination = edge_index[1]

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


def normalize_radar_features(features):

    """
    Feature scaling based on the observed Radar Ghost Dataset ranges.

    x, y: approximately +/- 80 metres
    radial velocity: approximately +/- 45 m/s
    amplitude: highly skewed, therefore log transformed
    """

    x = features[:, 0] / 80.0
    y = features[:, 1] / 80.0
    velocity = features[:, 2] / 45.0

    amplitude = torch.log1p(
        torch.clamp(features[:, 3], min=0.0)
    )

    amplitude = (amplitude - 16.0) / 3.0

    return torch.stack(
        [x, y, velocity, amplitude],
        dim=1
    )


def binary_classification_loss(logits, targets, valid_mask):

    """
    Binary cross entropy with a capped positive-class weight.
    """

    if valid_mask.sum() == 0:
        return logits.sum() * 0.0

    selected_logits = logits[valid_mask]
    selected_targets = targets[valid_mask].float()

    positives = selected_targets.sum()
    negatives = len(selected_targets) - positives

    if positives > 0:
        pos_weight = negatives / positives
        # Allow weights below 1: affinity positives are the majority.
        # This balances positive and negative affinity contributions.
        pos_weight = torch.clamp(pos_weight, min=0.01, max=300.0)
    else:
        pos_weight = torch.tensor(
            1.0,
            device=logits.device
        )

    return F.binary_cross_entropy_with_logits(
        selected_logits,
        selected_targets,
        pos_weight=pos_weight
    )


def pagnn_stage1_loss(
    outputs,
    stage1_targets,
    instance_ids,
    edge_index
):

    """
    Stage-1 supervision:

    1. Target likelihood:
       target point versus background.

    2. Point affinity:
       connected target points belonging to the same instance
       versus connected points belonging to different instances.
    """

    target_valid = stage1_targets >= 0
    target_binary = stage1_targets == 1

    target_loss = binary_classification_loss(
        outputs["target_logits"],
        target_binary,
        target_valid
    )

    if edge_index.shape[1] > 0:

        source = edge_index[0]
        destination = edge_index[1]

        source_is_target = target_binary[source]
        destination_is_target = target_binary[destination]

        valid_affinity = (
            source_is_target
            & destination_is_target
            & (instance_ids[source] > 0)
            & (instance_ids[destination] > 0)
        )

        affinity_targets = (
            instance_ids[source] == instance_ids[destination]
        )

        affinity_loss = binary_classification_loss(
            outputs["affinity_logits"],
            affinity_targets,
            valid_affinity
        )

    else:

        affinity_loss = target_loss * 0.0

    total_loss = target_loss + affinity_loss

    return {
        "total_loss": total_loss,
        "target_loss": target_loss,
        "affinity_loss": affinity_loss
    }
