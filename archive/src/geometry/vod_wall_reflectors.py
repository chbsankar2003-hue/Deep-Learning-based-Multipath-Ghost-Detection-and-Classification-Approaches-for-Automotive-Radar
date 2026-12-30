import numpy as np


def static_candidates(
    points,
    velocity_threshold=0.5,
    rcs_quantile=0.75,
):
    """
    Extract strong, approximately static radar returns.

    Features:
      0,1,2: XYZ
      3: RCS
      4: relative radial velocity
      5: ego-motion-compensated radial velocity
      6: temporal scan offset
    """
    if len(points) == 0:
        return points.copy()

    mask = np.abs(points[:, 5]) <= velocity_threshold
    static = points[mask]

    if len(static) < 8:
        return static

    threshold = np.quantile(static[:, 3], rcs_quantile)

    return static[static[:, 3] >= threshold]


def fit_line_ransac(
    points,
    threshold=0.30,
    iterations=400,
    min_inliers=12,
    seed=42,
):
    """
    Fit a 2D line in radar XY coordinates using RANSAC.

    Returns line candidates, not verified physical walls.
    """
    if len(points) < min_inliers:
        return []

    xy = points[:, :2]
    rng = np.random.default_rng(seed)

    best = None
    best_count = 0

    for _ in range(iterations):

        ids = rng.choice(len(xy), 2, replace=False)

        p1, p2 = xy[ids]

        direction = p2 - p1
        norm = np.linalg.norm(direction)

        if norm < 1e-5:
            continue

        direction = direction / norm

        delta = xy - p1

        # 2D perpendicular distance to the line.
        distances = np.abs(
            direction[0] * delta[:, 1]
            - direction[1] * delta[:, 0]
        )

        inliers = distances <= threshold

        count = int(inliers.sum())

        if count > best_count:
            best_count = count
            best = inliers

    if best is None or best_count < min_inliers:
        return []

    selected = points[best]
    xy_selected = selected[:, :2]

    center = xy_selected.mean(axis=0)

    _, _, vh = np.linalg.svd(
        xy_selected - center,
        full_matrices=False,
    )

    direction = vh[0]

    projections = (
        xy_selected - center
    ) @ direction

    length = float(
        projections.max() - projections.min()
    )

    temporal_offsets = sorted(
        set(np.rint(selected[:, 6]).astype(int).tolist())
    )

    return [{
        "num_points": int(len(selected)),
        "center_xy": center.tolist(),
        "direction_xy": direction.tolist(),
        "length_m": length,
        "temporal_offsets": temporal_offsets,
        "num_temporal_scans": len(temporal_offsets),
        "mean_rcs": float(selected[:, 3].mean()),
        "mean_compensated_velocity": float(
            selected[:, 5].mean()
        ),
        "persistent_across_scans": len(temporal_offsets) >= 2,
    }]


def extract_wall_candidates(points):
    candidates = static_candidates(points)

    if len(candidates) == 0:
        return candidates, []

    lines = fit_line_ransac(candidates)

    return candidates, lines
