"""
Reflection edges between clusters.   -> put in src/graph/reflection_graph.py   (numpy only)

For every wall and every ordered pair (i, j): does cluster j sit where the ghost of cluster i would
appear (3rd-order mirror image, or a 2nd-order position)? If yes -> edge i->j (+ reverse edge j->i).
Edge attributes (EDGE_DIM = 9):
  [is_3rd, is_2nd_wall_dir, is_2nd_obj_dir, is_reverse,
   position residual / tol, radial residual / tol, azimuth residual [rad],
   wall length / 10, wall distance from sensor / 20]
"""
import numpy as np

from src.geometry.mirror import ghost_candidates, match_tolerance, position_from_range_az
from src.geometry.reflectors import point_on_wall_extent

EDGE_DIM = 9


def _empty():
    return np.zeros((2, 0), dtype=np.int64), np.zeros((0, EDGE_DIM), dtype=np.float32)


def build_reflection_edges(centroids, cluster_radius, walls, sensor=(0.0, 0.0), tol_factor=1.5,
                           use_second_order=True):
    C = len(centroids)
    if C < 2 or not walls:
        return _empty()
    s = np.asarray(sensor, float)
    src, dst, attr = [], [], []
    rng_c = np.hypot(*(np.asarray(centroids) - s).T)
    for w in walls:
        w_len, w_dist = (w["t_max"] - w["t_min"]) / 10.0, abs(float((s - w["p0"]) @ w["n"])) / 20.0
        for i in range(C):
            g = ghost_candidates(centroids[i], w["p0"], w["n"], sensor=s)
            if g is None or not point_on_wall_extent(w, g["reflection_point"]):
                continue
            cands = [(0, g["o_mirror"], g["d_23"], g["az_r"])]
            if use_second_order:
                cands += [(1, position_from_range_az(g["d_12_22"], g["az_r"], s), g["d_12_22"], g["az_r"]),
                          (2, position_from_range_az(g["d_12_22"], g["az_o"], s), g["d_12_22"], g["az_o"])]
            for j in range(C):
                if j == i:
                    continue
                tol = tol_factor * match_tolerance(rng_c[j]) + cluster_radius[j]
                for kind, pos, d_pred, az_pred in cands:
                    res = np.linalg.norm(np.asarray(centroids[j]) - pos)
                    if res > tol:
                        continue
                    az_j = np.arctan2(*(np.asarray(centroids[j]) - s)[::-1])
                    daz = float((az_j - az_pred + np.pi) % (2 * np.pi) - np.pi)
                    onehot = [kind == 0, kind == 1, kind == 2]
                    for a, b, rev in ((i, j, 0.0), (j, i, 1.0)):
                        src.append(a); dst.append(b)
                        attr.append(onehot + [rev, res / tol, (rng_c[j] - d_pred) / tol, daz, w_len, w_dist])
    if not src:
        return _empty()
    return np.array([src, dst], dtype=np.int64), np.asarray(attr, dtype=np.float32)


def build_plain_edges(n_clusters):
    """Ablation: fully connected cluster graph WITHOUT any physics (attributes all zero)."""
    if n_clusters < 2:
        return _empty()
    s, d = np.where(~np.eye(n_clusters, dtype=bool))
    return np.stack([s, d]).astype(np.int64), np.zeros((len(s), EDGE_DIM), dtype=np.float32)
