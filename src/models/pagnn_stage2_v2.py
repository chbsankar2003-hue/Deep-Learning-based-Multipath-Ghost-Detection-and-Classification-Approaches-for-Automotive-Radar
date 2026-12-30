"""PAGNN Stage 2, corrected.

Problem in PAGNNStage2 (src/models/pagnn_paper.py): EdgeConv aggregates neighbour messages only. An object
without a spatial neighbour within 4 m therefore gets an all-zero embedding, its own eight features are lost,
and the second EdgeConv also erases anything the reflection attention added. Every isolated object receives the
same score.

Fix: add a self-loop i -> i to the spatial graph (message h([x_i, 0])), as in the usual EdgeConv/DGCNN k-NN graph
that contains the point itself. No new parameters, checkpoints keep the same shapes.

Optional extension (null_option=True): the attention softmax gets one extra "no reflection" choice with score 0.
Without it, an object with ONE incoming reflection edge always has attention weight 1, whatever the physics says.
always_output: the output layer has a bias. The old model skips the layer in a frame without any reflection edge and
was trained frame by frame. The new variants are trained on batches of frames, where the layer always acts, so it must
also act on a single frame without edges. Otherwise a frame would be scored differently alone and in a batch.
edge_dim > 1 lets the physics bias see more than the single consistency value (used for 2nd-order hypotheses).
"""
import math

import torch
from torch import nn

from src.models.pagnn_paper import EdgeConv


def add_self_loops(edge_index, n):
    loop = torch.arange(n, device=edge_index.device)
    return torch.cat([edge_index, torch.stack([loop, loop])], dim=1)


class ReflectionAttention(nn.Module):
    def __init__(self, channels, edge_dim=1, null_option=False, always_output=False):
        super().__init__()
        self.query = nn.Linear(channels, channels, bias=False)
        self.key = nn.Linear(channels, channels, bias=False)
        self.value = nn.Linear(channels, channels, bias=False)
        self.physics_bias = nn.Sequential(nn.Linear(edge_dim, channels // 2), nn.ReLU(), nn.Linear(channels // 2, 1))
        self.output = nn.Linear(channels, channels)
        self.edge_value = nn.Linear(edge_dim, channels, bias=False) if edge_dim > 1 else None
        self.edge_dim, self.null_option, self.always_output, self.scale = edge_dim, null_option, always_output, math.sqrt(channels)

    def forward(self, x, edge_index, edge_attr):
        if edge_index.shape[1] == 0:
            return x + self.output(torch.zeros_like(x)) if self.always_output else x
        n, (src, dst) = x.shape[0], edge_index
        edge_attr = edge_attr.reshape(-1, self.edge_dim).to(x)
        score = (self.query(x)[dst] * self.key(x)[src]).sum(-1) / self.scale
        score = score + self.physics_bias(edge_attr).squeeze(-1)
        top = score.new_full((n,), 0.0 if self.null_option else -torch.inf)
        top = top.scatter_reduce(0, dst, score.detach(), reduce="amax", include_self=True)
        weight = torch.exp(score - top[dst])
        base = torch.exp(-top) if self.null_option else score.new_zeros((n,))
        attention = weight / base.index_add(0, dst, weight)[dst].clamp_min(1e-12)
        message = self.value(x)[src]
        if self.edge_value is not None:
            message = message + self.edge_value(edge_attr)
        return x + self.output(x.new_zeros(x.shape).index_add(0, dst, attention[:, None] * message))


class PAGNNStage2V2(nn.Module):
    def __init__(self, input_channels=8, hidden_channels=64, edge_dim=1, null_option=False, self_loops=True, always_output=False):
        super().__init__()
        self.self_loops = self_loops
        self.edge_conv1 = EdgeConv(input_channels, hidden_channels)
        self.reflection_attention = ReflectionAttention(hidden_channels, edge_dim, null_option, always_output)
        self.edge_conv2 = EdgeConv(hidden_channels, hidden_channels)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2), nn.ReLU(), nn.Dropout(p=0.1),
            nn.Linear(hidden_channels // 2, 1))

    def forward(self, x, spatial, reflection, edge_attr):
        if self.self_loops:
            spatial = add_self_loops(spatial, len(x))
        h = self.edge_conv1(x, spatial)
        h = self.reflection_attention(h, reflection, edge_attr)
        return {"ghost_logits": self.classifier(self.edge_conv2(h, spatial)).squeeze(-1)}
