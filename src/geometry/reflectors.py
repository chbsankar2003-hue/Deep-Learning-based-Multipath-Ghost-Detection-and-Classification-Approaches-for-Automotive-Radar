"""
Wall (reflector) extraction from 2-D static radar points with sequential RANSAC.
-> put in src/geometry/reflectors.py

Idea (Kopp et al.): cluster the STATIONARY detections, fit line segments with RANSAC.
Each wall: p0 (point on it), n (unit normal), d (unit direction), t_min/t_max (extent), inliers.
"""
import numpy as np


def select_static(points_xy, velocity, v_threshold=0.5):
    """Boolean mask of detections whose (compensated) radial velocity is ~0."""
    return np.abs(np.asarray(velocity)) < v_threshold


def _fit_line_tls(pts):
    """Total-least-squares line: returns centroid and unit direction (PCA)."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def fit_walls_ransac(points_xy, dist_thresh=0.15, min_inliers=15, min_length=2.0,
                     max_walls=8, iters=300, seed=0):
    rng = np.random.default_rng(seed)
    pts = np.asarray(points_xy, float)
    remaining = np.arange(len(pts))
    walls = []
    while len(walls) < max_walls and len(remaining) >= min_inliers:
        best = None
        P = pts[remaining]
        for _ in range(iters):
            i, j = rng.choice(len(P), 2, replace=False)
            d = P[j] - P[i]
            if np.linalg.norm(d) < 1e-6:
                continue
            d = d / np.linalg.norm(d)
            nrm = np.array([-d[1], d[0]])
            inl = np.abs((P - P[i]) @ nrm) < dist_thresh
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < min_inliers:
            break
        c, d = _fit_line_tls(P[best])                       # refine on all inliers
        nrm = np.array([-d[1], d[0]])
        inl = np.abs((P - c) @ nrm) < dist_thresh
        t = (P[inl] - c) @ d
        if t.max() - t.min() >= min_length and inl.sum() >= min_inliers:
            walls.append({"p0": c, "n": nrm, "d": d, "t_min": float(t.min()), "t_max": float(t.max()),
                          "inliers": remaining[inl]})
        remaining = remaining[~inl]            # remove the points (even if rejected, avoids loops)
    return walls


def point_on_wall_extent(wall, x, margin=0.5):
    """Is the (projected) point x inside the wall segment (+ margin)?"""
    t = (np.asarray(x, float) - wall["p0"]) @ wall["d"]
    return wall["t_min"] - margin <= t <= wall["t_max"] + margin
