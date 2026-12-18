import numpy as np

from src.geometry.pagnn_hough import extract_reflectors_hough
from src.graph.pagnn_paper_graph import (
    cluster_stage1_points,
    build_paper_object_graph,
)


def test_clustering_uses_only_predicted_points_and_affinity():
    edges = np.array([[0, 1, 2], [1, 2, 3]])
    target = np.array([0.9, 0.9, 0.9, 0.1])
    affinity = np.array([0.9, 0.9, 0.99])
    groups = cluster_stage1_points(edges, target, affinity)
    assert len(groups) == 1
    assert set(groups[0]) == {0, 1, 2}


def test_hough_finds_a_line_reflector():
    x = np.linspace(-5, 5, 80)
    points = np.column_stack([x, np.full_like(x, 3.0)])
    velocity = np.zeros(len(points))
    walls = extract_reflectors_hough(points, velocity)
    assert len(walls) >= 1
    assert walls[0]["length"] >= 2.0


def test_object_graph_has_eight_features_and_binary_labels():
    raw = np.array([
        [10.0, 2.0, 1.0, 100.0],
        [10.2, 2.1, 1.2, 110.0],
        [15.0, 4.0, 2.0, 90.0],
        [15.2, 4.1, 2.1, 95.0],
    ], dtype=np.float32)

    members = [np.array([0, 1]), np.array([2, 3])]
    labels = np.array([1, 1, 2, 2])
    graph = build_paper_object_graph(
        raw, members, [], point_labels=labels
    )

    assert graph["X"].shape == (2, 8)
    assert graph["Y"].tolist() == [0, 1]
    assert graph["reflection_edge_index"].shape[0] == 2
    assert graph["physics_consistency"].shape == (0,)


def test_equal_real_ghost_cluster_is_ignored():
    raw = np.array([
        [10.0, 2.0, 1.0, 100.0],
        [10.2, 2.1, 1.2, 110.0],
    ], dtype=np.float32)

    graph = build_paper_object_graph(
        raw,
        [np.array([0, 1])],
        [],
        point_labels=np.array([1, 2]),
    )

    assert graph["Y"].tolist() == [-1]


def test_majority_real_and_ghost_labels():
    raw = np.array([
        [10.0, 2.0, 1.0, 100.0],
        [10.2, 2.1, 1.2, 110.0],
        [10.3, 2.2, 1.1, 105.0],
        [15.0, 4.0, 2.0, 90.0],
        [15.2, 4.1, 2.1, 95.0],
        [15.3, 4.2, 2.2, 98.0],
    ], dtype=np.float32)

    graph = build_paper_object_graph(
        raw,
        [np.array([0, 1, 2]), np.array([3, 4, 5])],
        [],
        point_labels=np.array([1, 1, 2, 2, 2, 1]),
    )

    assert graph["Y"].tolist() == [0, 1]


def test_preprocessing_removes_low_doppler_and_preserves_indices():
    from src.geometry.pagnn_preprocessing import prepare_pagnn_frame

    raw = np.array([
        [1.0, 1.0, 0.01, 10.0],
        [2.0, 1.0, 1.00, 20.0],
        [3.0, 1.0, -0.02, 30.0],
        [4.0, 1.0, 2.00, 40.0],
    ], dtype=np.float32)

    filtered, original_indices, reflectors = prepare_pagnn_frame(raw)

    assert np.all(np.abs(filtered[:, 2]) >= 0.05)
    assert np.array_equal(filtered, raw[original_indices])
    assert np.array_equal(original_indices, np.array([1, 3]))
