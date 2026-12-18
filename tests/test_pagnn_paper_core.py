import torch

from src.models.pagnn_paper import (
    PAGNNStage1,
    PAGNNStage2,
    PhysicsAwareReflectionAttention,
    binary_focal_loss,
    stage1_bce_loss,
)


def test_stage1_shapes_and_gradients():
    torch.manual_seed(7)
    model = PAGNNStage1(input_channels=4, hidden_channels=32)
    points = torch.randn(12, 4)
    edges = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [1, 2, 3, 4, 5, 6, 7, 8],
    ])
    out = model(points, edges)

    assert out["embeddings"].shape == (12, 32)
    assert out["target_logits"].shape == (12,)
    assert out["affinity_logits"].shape == (8,)

    loss, _ = stage1_bce_loss(
        out,
        torch.randint(0, 2, (12,)).float(),
        torch.randint(0, 2, (8,)).float(),
    )
    loss.backward()
    assert model.target_head[-1].weight.grad is not None
    assert model.affinity_head[-1].weight.grad is not None


def test_stage1_empty_edges():
    model = PAGNNStage1()
    out = model(torch.randn(5, 4), torch.empty((2, 0), dtype=torch.long))
    assert out["embeddings"].shape == (5, 64)
    assert out["affinity_logits"].numel() == 0


def test_reflection_attention_empty_edges_is_identity():
    layer = PhysicsAwareReflectionAttention(16)
    x = torch.randn(5, 16)
    result = layer(
        x,
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((0,)),
    )
    assert torch.allclose(result, x)


def test_stage2_shapes_and_gradients():
    torch.manual_seed(11)
    model = PAGNNStage2(input_channels=8, hidden_channels=32)
    objects = torch.randn(10, 8)

    spatial_edges = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [1, 2, 3, 4, 5, 6, 7, 8, 9],
    ])
    # Directed: hypothesised real object -> candidate ghost object.
    reflection_edges = torch.tensor([
        [0, 2, 4],
        [5, 6, 9],
    ])
    consistency = torch.tensor([0.9, 0.7, 0.8])

    out = model(objects, spatial_edges, reflection_edges, consistency)
    assert out["object_embeddings"].shape == (10, 32)
    assert out["ghost_logits"].shape == (10,)

    loss = binary_focal_loss(
        out["ghost_logits"], torch.randint(0, 2, (10,)).float()
    )
    loss.backward()
    assert model.classifier[-1].weight.grad is not None
    assert model.reflection_attention.physics_bias[0].weight.grad is not None


def test_focal_loss_is_finite():
    logits = torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)
    targets = torch.tensor([0.0, 1.0, 1.0])
    loss = binary_focal_loss(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None



def test_stage1_supervision_separates_real_and_ghost_instances():
    from src.models.pagnn_paper import build_stage1_supervision

    # Instance 27 deliberately occurs in both real and ghost classes,
    # matching the mixed-ID case found in the dataset audit.
    stage1 = torch.tensor([1, 1, 1, 1, 0, -1])
    classes = torch.tensor([1, 1, 2, 2, 0, -1])
    instance_ids = torch.tensor([27, 27, 27, 19, 0, 0])

    edges = torch.tensor([
        [0, 0, 2, 1, 4, 5],
        [1, 2, 3, 3, 0, 0],
    ])

    sup = build_stage1_supervision(stage1, classes, instance_ids, edges)

    assert sup["affinity_mask"].tolist() == [
        True, True, True, True, False, False
    ]
    # Same real instance -> positive.
    assert sup["affinity_labels"][0].item() == 1.0
    # Same numeric ID but real-to-ghost -> negative.
    assert sup["affinity_labels"][1].item() == 0.0
    # Different ghost instances -> negative.
    assert sup["affinity_labels"][2].item() == 0.0
    # Real-to-ghost with different IDs -> negative.
    assert sup["affinity_labels"][3].item() == 0.0
    assert sup["target_mask"].tolist() == [
        True, True, True, True, True, False
    ]


def test_stage1_supervision_empty_graph():
    from src.models.pagnn_paper import build_stage1_supervision

    sup = build_stage1_supervision(
        torch.tensor([1, 0, -1]),
        torch.tensor([1, 0, -1]),
        torch.tensor([5, 0, 0]),
        torch.empty((2, 0), dtype=torch.long),
    )
    assert sup["affinity_labels"].numel() == 0
    assert sup["affinity_mask"].numel() == 0
    assert sup["target_mask"].tolist() == [True, True, False]
