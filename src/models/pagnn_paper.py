"""Paper-aligned PAGNN model components.

Graph convention:
    edge_index[0] = source node
    edge_index[1] = destination node

For reflection edges, source is the hypothesised real object and
destination is the candidate ghost object.
"""

import math
import torch
from torch import nn
import torch.nn.functional as F


def _validate_edges(edge_index, num_nodes):
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    if edge_index.numel():
        if edge_index.min() < 0 or edge_index.max() >= num_nodes:
            raise ValueError("edge_index contains an invalid node index")


def _max_aggregate(messages, destination, num_nodes):
    """Max aggregation, with zero output for nodes with no incoming edges."""
    if messages.shape[0] == 0:
        return messages.new_zeros((num_nodes, messages.shape[-1]))

    out = messages.new_full(
        (num_nodes, messages.shape[-1]), -torch.inf
    )
    index = destination[:, None].expand_as(messages)
    out.scatter_reduce_(0, index, messages, reduce="amax", include_self=True)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


class EdgeConv(nn.Module):
    """EdgeConv using max_j h([x_i, x_j - x_i])."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * in_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
        )

    def forward(self, x, edge_index):
        _validate_edges(edge_index, x.shape[0])
        if edge_index.shape[1] == 0:
            return x.new_zeros((x.shape[0], self.message_mlp[-2].out_features))

        source, destination = edge_index
        message_input = torch.cat(
            [x[destination], x[source] - x[destination]], dim=-1
        )
        messages = self.message_mlp(message_input)
        return _max_aggregate(messages, destination, x.shape[0])


class PAGNNStage1(nn.Module):
    """Point-level target and pairwise-affinity prediction."""

    def __init__(self, input_channels=4, hidden_channels=64):
        super().__init__()
        self.edge_conv = EdgeConv(input_channels, hidden_channels)
        self.target_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1),
        )
        self.affinity_head = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, points, edge_index):
        """Return point embeddings, target logits and edge-affinity logits."""
        embeddings = self.edge_conv(points, edge_index)
        target_logits = self.target_head(embeddings).squeeze(-1)

        if edge_index.shape[1]:
            source, destination = edge_index
            pair_features = torch.cat(
                [embeddings[source], embeddings[destination]], dim=-1
            )
            affinity_logits = self.affinity_head(pair_features).squeeze(-1)
        else:
            affinity_logits = points.new_empty((0,))

        return {
            "embeddings": embeddings,
            "target_logits": target_logits,
            "affinity_logits": affinity_logits,
        }


def stage1_bce_loss(outputs, target_labels, affinity_labels,
                    target_mask=None, affinity_mask=None):
    """BCE supervision for point targets and graph-edge affinities."""
    target_logits = outputs["target_logits"]
    affinity_logits = outputs["affinity_logits"]

    if target_mask is None:
        target_mask = torch.ones_like(target_labels, dtype=torch.bool)
    if affinity_mask is None:
        affinity_mask = torch.ones_like(affinity_labels, dtype=torch.bool)

    target_loss = F.binary_cross_entropy_with_logits(
        target_logits[target_mask], target_labels.float()[target_mask]
    ) if target_mask.any() else target_logits.sum() * 0.0

    affinity_loss = F.binary_cross_entropy_with_logits(
        affinity_logits[affinity_mask],
        affinity_labels.float()[affinity_mask],
    ) if affinity_mask.any() else affinity_logits.sum() * 0.0

    return target_loss + affinity_loss, {
        "target_bce": target_loss.detach(),
        "affinity_bce": affinity_loss.detach(),
    }


class PhysicsAwareReflectionAttention(nn.Module):
    """Attention restricted to reflection edges, with physics consistency bias.

    For directed edge j -> i:
      score_ij = q_i . k_j / sqrt(d) + MLP(e_ij)
      e_ij is the geometric reflection-consistency scalar.
    """

    def __init__(self, channels):
        super().__init__()
        self.query = nn.Linear(channels, channels, bias=False)
        self.key = nn.Linear(channels, channels, bias=False)
        self.value = nn.Linear(channels, channels, bias=False)
        self.physics_bias = nn.Sequential(
            nn.Linear(1, channels // 2),
            nn.ReLU(),
            nn.Linear(channels // 2, 1),
        )
        self.output = nn.Linear(channels, channels)
        self.scale = math.sqrt(channels)

    def forward(self, x, reflection_edge_index, physics_consistency):
        n = x.shape[0]
        _validate_edges(reflection_edge_index, n)

        if reflection_edge_index.shape[1] == 0:
            return x

        source, destination = reflection_edge_index
        physics_consistency = physics_consistency.reshape(-1, 1).to(x)

        if physics_consistency.shape[0] != source.shape[0]:
            raise ValueError("One physics-consistency value is required per reflection edge")

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = (q[destination] * k[source]).sum(-1) / self.scale
        scores = scores + self.physics_bias(physics_consistency).squeeze(-1)

        # Stable softmax independently over incoming reflection edges per node.
        max_per_node = scores.new_full((n,), -torch.inf)
        max_per_node.scatter_reduce_(
            0, destination, scores, reduce="amax", include_self=True
        )
        exp_scores = torch.exp(scores - max_per_node[destination])
        denominator = scores.new_zeros((n,))
        denominator.index_add_(0, destination, exp_scores)
        attention = exp_scores / denominator[destination].clamp_min(1e-12)

        aggregate = x.new_zeros((n, x.shape[-1]))
        aggregate.index_add_(
            0, destination, attention[:, None] * v[source]
        )
        return x + self.output(aggregate)


class PAGNNStage2(nn.Module):
    """Object-level EdgeConv -> reflection attention -> EdgeConv -> classifier.

    Object features follow the paper's eight-field representation:
    [mean_x, mean_y, mean_velocity, mean_amplitude, radius,
     point_count, nearest_reflector_distance, occlusion_score].
    """

    def __init__(self, input_channels=8, hidden_channels=64):
        super().__init__()
        self.edge_conv1 = EdgeConv(input_channels, hidden_channels)
        self.reflection_attention = PhysicsAwareReflectionAttention(
            hidden_channels
        )
        self.edge_conv2 = EdgeConv(hidden_channels, hidden_channels)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, object_features, spatial_edge_index,
                reflection_edge_index, physics_consistency):
        h = self.edge_conv1(object_features, spatial_edge_index)
        h = self.reflection_attention(
            h, reflection_edge_index, physics_consistency
        )
        h = self.edge_conv2(h, spatial_edge_index)
        return {
            "object_embeddings": h,
            "ghost_logits": self.classifier(h).squeeze(-1),
        }


def binary_focal_loss(logits, targets, alpha=0.25, gamma=2.0,
                      reduction="mean"):
    """Binary focal loss for real/ghost classification."""
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    p_t = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * (1.0 - p_t).pow(gamma) * bce

    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    if reduction != "mean":
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")
    return loss.mean()



def build_stage1_supervision(stage1_targets, target_labels, instance_ids, edge_index):
    """
    Build leakage-safe PAGNN Stage-1 supervision.

    stage1_targets: 0=background, 1=real-or-ghost target, -1=ignored
    target_labels: 0=background, 1=real, 2=ghost, -1=ignored
    instance_ids: dataset instance IDs
    edge_index: [2,E], source -> destination

    Affinity is positive only for points belonging to the same instance
    AND the same semantic target class (real or ghost).
    """
    stage1_targets = stage1_targets.long()
    target_labels = target_labels.long()
    instance_ids = instance_ids.long()

    target_mask = stage1_targets >= 0
    binary_targets = (stage1_targets == 1).float()

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2,E]")

    if edge_index.shape[1] == 0:
        return {
            "target_labels": binary_targets,
            "target_mask": target_mask,
            "affinity_labels": stage1_targets.new_empty((0,), dtype=torch.float32),
            "affinity_mask": torch.empty((0,), dtype=torch.bool, device=stage1_targets.device),
        }

    source, destination = edge_index.long()

    source_valid = (
        (stage1_targets[source] == 1)
        & (target_labels[source] >= 1)
        & (target_labels[source] <= 2)
        & (instance_ids[source] > 0)
    )
    destination_valid = (
        (stage1_targets[destination] == 1)
        & (target_labels[destination] >= 1)
        & (target_labels[destination] <= 2)
        & (instance_ids[destination] > 0)
    )

    affinity_mask = source_valid & destination_valid

    same_instance = instance_ids[source] == instance_ids[destination]
    same_class = target_labels[source] == target_labels[destination]
    affinity_labels = (same_instance & same_class).float()

    return {
        "target_labels": binary_targets,
        "target_mask": target_mask,
        "affinity_labels": affinity_labels,
        "affinity_mask": affinity_mask,
    }
