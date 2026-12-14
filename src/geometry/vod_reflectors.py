"""
Initial static urban reflector candidate extraction for VoD.

Uses:
    x, y              radar position
    RCS               radar cross section
    compensated_velocity

This is a candidate extraction stage, not ground-truth ghost
labelling. It identifies strong, approximately static radar
returns that may correspond to urban reflectors.
"""

import numpy as np
from sklearn.cluster import DBSCAN


def extract_static_candidates(
    points,
    velocity_threshold=0.5,
    rcs_quantile=0.75,
):
    if len(points) == 0:
        return np.empty((0, 7), dtype=np.float32)

    # Feature 5 is the supplied compensated Doppler velocity.
    static_mask = (
        np.abs(points[:, 5]) <= velocity_threshold
    )

    static = points[static_mask]

    if len(static) < 8:
        return static

    # Keep strong returns. RCS is feature 3.
    threshold = np.quantile(
        static[:, 3],
        rcs_quantile,
    )

    strong = static[static[:, 3] >= threshold]

    return strong


def cluster_reflector_candidates(
    candidates,
    eps=0.75,
    min_samples=5,
):
    if len(candidates) == 0:
        return []

    xy = candidates[:, :2]

    labels = DBSCAN(
        eps=eps,
        min_samples=min_samples,
    ).fit_predict(xy)

    results = []

    for cluster_id in sorted(set(labels)):

        if cluster_id < 0:
            continue

        cluster = candidates[labels == cluster_id]

        xy_cluster = cluster[:, :2]

        center = xy_cluster.mean(axis=0)

        if len(xy_cluster) >= 2:
            covariance = np.cov(
                xy_cluster.T,
                bias=True,
            )

            eigenvalues, eigenvectors = np.linalg.eigh(
                covariance
            )

            order = np.argsort(eigenvalues)[::-1]

            eigenvalues = eigenvalues[order]
            direction = eigenvectors[:, order[0]]

            length = float(
                4.0 * np.sqrt(max(eigenvalues[0], 0))
            )

            width = float(
                4.0 * np.sqrt(max(eigenvalues[1], 0))
            )
        else:
            direction = np.array([1.0, 0.0])
            length = 0.0
            width = 0.0

        results.append({
            "cluster_id": int(cluster_id),
            "num_points": int(len(cluster)),
            "center_xy": center.tolist(),
            "direction_xy": direction.tolist(),
            "length_estimate_m": length,
            "width_estimate_m": width,
            "mean_rcs": float(cluster[:, 3].mean()),
            "mean_compensated_velocity": float(
                cluster[:, 5].mean()
            ),
        })

    return results


def extract_reflectors(points):

    candidates = extract_static_candidates(points)

    clusters = cluster_reflector_candidates(candidates)

    return candidates, clusters
