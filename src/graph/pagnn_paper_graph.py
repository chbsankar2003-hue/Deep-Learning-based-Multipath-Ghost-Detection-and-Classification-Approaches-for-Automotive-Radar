"""Point clustering and object graph construction for the PAGNN pipeline."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from src.geometry.pagnn_hough import (
    extract_reflectors_hough,
    point_segment_distance,
    mirror_across_line,
    reflection_point,
    ray_is_occluded,
)


def cluster_stage1_points(
    edge_index,
    target_prob,
    affinity_prob,
    target_threshold=0.5,
    affinity_threshold=0.6,
):
    """Cluster predicted target points using thresholded affinity edges."""
    target_prob = np.asarray(target_prob)
    affinity_prob = np.asarray(affinity_prob)
    edges = np.asarray(edge_index, dtype=np.int64)

    n = len(target_prob)
    selected = np.flatnonzero(target_prob >= target_threshold)
    if len(selected) == 0:
        return []

    mapping = np.full(n, -1, dtype=np.int64)
    mapping[selected] = np.arange(len(selected))

    if edges.shape[1] != len(affinity_prob):
        raise ValueError("There must be one affinity score per point-graph edge")

    keep = (
        (target_prob[edges[0]] >= target_threshold)
        & (target_prob[edges[1]] >= target_threshold)
        & (affinity_prob >= affinity_threshold)
    )

    src = mapping[edges[0, keep]]
    dst = mapping[edges[1, keep]]
    m = len(selected)

    if len(src):
        rows = np.concatenate([src, dst])
        cols = np.concatenate([dst, src])
        adjacency = coo_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(m, m)
        ).tocsr()
    else:
        adjacency = coo_matrix((m, m))

    _, component_ids = connected_components(
        adjacency, directed=False, return_labels=True
    )

    return [
        selected[component_ids == component]
        for component in np.unique(component_ids)
    ]


def _cluster_features(raw, members, reflectors, sensor):
    points = raw[members]
    xy = points[:, :2]
    centre = xy.mean(axis=0)
    velocity = float(points[:, 2].mean())
    amplitude = float(points[:, 3].mean())
    radius = float(np.linalg.norm(xy - centre, axis=1).max(initial=0.0))
    count = len(members)

    if reflectors:
        nearest = min(
            point_segment_distance(centre, w["p0"], w["p1"])
            for w in reflectors
        )
        occluded = ray_is_occluded(sensor, centre, reflectors)
        # Approximation pending exact paper-equation verification.
        occlusion_score = float(np.tanh(1.0) if occluded else -np.tanh(1.0))
    else:
        nearest = 80.0
        occlusion_score = 0.0

    # Eight fields in the paper's order.
    features = np.array([
        centre[0], centre[1], velocity, amplitude,
        radius, float(count), nearest, occlusion_score,
    ], dtype=np.float32)

    return features, centre, radius


def build_paper_object_graph(
    raw,
    members,
    reflectors,
    sensor=(3.624, 0.0),
    spatial_k=16,
    spatial_radius=4.0,
    ghost_tolerance=2.0,
    point_labels=None,
):
    """
    Construct the object graph from Stage-1 clusters.

    Ground-truth point labels are used only to assign cluster labels after
    clustering. They do not influence nodes, features or edges.

    Returns:
      X: [M,8] object features
      Y: [M] labels (0 real, 1 ghost; -1 ignored/mixed)
      spatial_edge_index: [2,Es]
      reflection_edge_index: [2,Er], real-hypothesis -> ghost-candidate
      physics_consistency: [Er], exp(-geometric residual)
      members: point indices for each object
    """
    raw = np.asarray(raw, dtype=np.float32)
    sensor = np.asarray(sensor, dtype=np.float64)
    members = [np.asarray(m, dtype=np.int64) for m in members]

    if not members:
        return None

    X, centres, radii, Ys, retained = [], [], [], [], []

    for group in members:
        if len(group) == 0:
            continue

        feat, centre, radius = _cluster_features(raw, group, reflectors, sensor)
        X.append(feat)
        centres.append(centre)
        radii.append(radius)
        retained.append(group)

        if point_labels is None:
            Ys.append(-1)
        else:
            labels = np.asarray(point_labels)[group]
            labels = labels[(labels == 1) | (labels == 2)]
            if len(labels) == 0:
                Ys.append(-1)
            else:
                counts = np.bincount(labels.astype(np.int64), minlength=3)
                # 0 = real, 1 = ghost. Ties are ambiguous and ignored.
                if counts[1] > counts[2]:
                    Ys.append(0)
                elif counts[2] > counts[1]:
                    Ys.append(1)
                else:
                    Ys.append(-1)

    X = np.asarray(X, dtype=np.float32)
    centres = np.asarray(centres, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    Ys = np.asarray(Ys, dtype=np.int64)
    n = len(X)

    # Spatial radius-truncated kNN graph.
    spatial_src, spatial_dst = [], []
    if n > 1:
        tree = cKDTree(centres)
        for dst, centre in enumerate(centres):
            distances, indices = tree.query(
                centre, k=min(spatial_k + 1, n),
                distance_upper_bound=spatial_radius
            )
            for distance, src in zip(np.atleast_1d(distances), np.atleast_1d(indices)):
                if not np.isfinite(distance) or src >= n or src == dst:
                    continue
                spatial_src.append(int(src))
                spatial_dst.append(dst)

    spatial_edges = (
        np.asarray([spatial_src, spatial_dst], dtype=np.int64)
        if spatial_src else np.zeros((2, 0), dtype=np.int64)
    )

    # Reflection edges: connect an object to detections within 2m of
    # its specular mirror prediction. Direction is hypothesised real -> ghost.
    reflection_src, reflection_dst, consistency = [], [], []
    for i, centre in enumerate(centres):
        for wall in reflectors:
            mirrored = mirror_across_line(centre, wall)
            hit = reflection_point(sensor, mirrored, wall)
            if hit is None:
                continue

            for j, candidate in enumerate(centres):
                if i == j:
                    continue
                residual = float(np.linalg.norm(candidate - mirrored))
                if residual <= ghost_tolerance:
                    reflection_src.append(i)
                    reflection_dst.append(j)
                    consistency.append(float(np.exp(-residual)))

    reflection_edges = (
        np.asarray([reflection_src, reflection_dst], dtype=np.int64)
        if reflection_src else np.zeros((2, 0), dtype=np.int64)
    )

    return {
        "X": X,
        "Y": Ys,
        "members": retained,
        "centres": centres.astype(np.float32),
        "spatial_edge_index": spatial_edges,
        "reflection_edge_index": reflection_edges,
        "physics_consistency": np.asarray(consistency, dtype=np.float32),
        "reflectors": reflectors,
    }


def build_frame_paper_graph(
    raw,
    target_prob,
    affinity_prob,
    edge_index,
    point_labels=None,
    sensor=(3.624, 0.0),
    reflectors=None,
):
    """Build Stage-2 graph from already-preprocessed Stage-1 point predictions."""
    raw = np.asarray(raw, dtype=np.float32)
    members = cluster_stage1_points(
        edge_index, target_prob, affinity_prob,
        target_threshold=0.5, affinity_threshold=0.6,
    )

    if not members:
        return None

    if reflectors is None:
        static = np.abs(raw[:, 2]) < 0.05
        reflectors = extract_reflectors_hough(
            raw[static, :2],
            raw[static, 2],
        )

    return build_paper_object_graph(
        raw, members, reflectors, sensor=sensor,
        point_labels=point_labels,
    )
