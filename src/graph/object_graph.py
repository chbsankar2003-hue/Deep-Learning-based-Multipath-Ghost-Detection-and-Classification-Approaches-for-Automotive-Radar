"""
Shared object-graph construction for PAGNN Stage 2.     -> src/graph/object_graph.py
numpy / scipy only.  Replaces the duplicated make_object_graph / make_graph in the train and
evaluate scripts and adds REFLECTION edges (needs src/graph/reflection_graph.py + src/geometry/*).

Everything is computed from Stage-1 predictions and radar points only. Ground-truth labels are used
solely to attach a training/evaluation label to each object (never to build the graph).
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.geometry.reflectors import select_static, fit_walls_ransac
from src.graph.reflection_graph import build_reflection_edges, EDGE_DIM as PHYS_DIM

EDGE_DIM = PHYS_DIM + 3          # 9 physics attributes + (dx, dy, dv)
MAX_OBJECT_DISTANCE, OBJECT_K = 35.0, 8


def build_objects(raw, labels, edges, target_prob, affinity_prob, target_thr=0.91, affinity_thr=0.40,
                  min_purity=None, physics=True, sensor=(0.0, 0.0), extra_tol=0.0):
    """
    raw [N,4] (x, y, vr, amp) | labels [N] (-1 ignore, 0 bg, 1 real, 2 ghost) | edges [2,E] stage-1 graph.
    Returns None or dict: X[n,11], Y[n], purity[n], members(list of point-index arrays),
    edge_index[2,E'], edge_attr[E',12], phys_in[n] (# incoming reflection edges),
    fwd_in[n] (# incoming FORWARD reflection edges = this object looks like a ghost of another), n_walls.
    min_purity=None keeps every cluster (use for evaluation); 0.6 drops mixed clusters (training only).
    """
    predicted = target_prob >= target_thr
    idx = np.flatnonzero(predicted)
    if len(idx) == 0:
        return None
    mapping = np.full(len(raw), -1, np.int64); mapping[idx] = np.arange(len(idx))
    keep = predicted[edges[0]] & predicted[edges[1]] & (affinity_prob >= affinity_thr)
    a, b = mapping[edges[0][keep]], mapping[edges[1][keep]]
    adj = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(idx),) * 2).tocsr()
    _, cid = connected_components(adj, directed=False, return_labels=True)

    X, Y, pur, members = [], [], [], []
    for c in np.unique(cid):
        m = idx[cid == c]
        lab = labels[m]; lab = lab[lab >= 0]
        if len(lab) == 0:
            continue
        cnt = np.bincount(lab.astype(np.int64), minlength=3); y = int(np.argmax(cnt))
        p = raw[m]; x, yy, vr = p[:, 0], p[:, 1], p[:, 2]; amp = np.log1p(np.maximum(p[:, 3], 0))
        X.append([x.mean() / 80, yy.mean() / 80, x.std() / 20, yy.std() / 20, vr.mean() / 45, vr.std() / 20,
                  amp.mean() / 20, amp.std() / 5, np.log1p(len(m)) / 5, (x.max() - x.min()) / 20,
                  (yy.max() - yy.min()) / 20])
        Y.append(y); pur.append(cnt[y] / cnt.sum()); members.append(m)
    if not X:
        return None
    X, Y, pur = np.asarray(X, np.float32), np.asarray(Y, np.int64), np.asarray(pur)
    if min_purity is not None:
        k = pur >= min_purity
        X, Y, pur = X[k], Y[k], pur[k]; members = [m for m, f in zip(members, k) if f]
        if len(X) == 0:
            return None
    n = len(X)
    pos, vel = X[:, :2] * 80.0, X[:, 4] * 45.0
    es, ed, ea = [], [], []

    def rel(s, d):                                   # edge s -> d : relative position / velocity
        return [(pos[s][0] - pos[d][0]) / MAX_OBJECT_DISTANCE, (pos[s][1] - pos[d][1]) / MAX_OBJECT_DISTANCE,
                (vel[s] - vel[d]) / 45.0]

    if n > 1:                                        # spatial k-nearest-object edges (physics part = zeros)
        dist = np.linalg.norm(pos[:, None] - pos[None], axis=2)
        for i in range(n):
            for j in [j for j in np.argsort(dist[i]) if j != i and dist[i, j] <= MAX_OBJECT_DISTANCE][:OBJECT_K]:
                es.append(j); ed.append(i); ea.append([0.0] * PHYS_DIM + rel(j, i))
    phys_in, fwd_in, n_walls = np.zeros(n, np.int64), np.zeros(n, np.int64), 0
    if physics and n > 1:                            # reflection edges from walls found in STATIC points
        static = select_static(raw[:, :2], raw[:, 2], 0.5) & ~predicted
        walls = fit_walls_ransac(raw[static, :2], dist_thresh=0.3, min_inliers=20, min_length=2.0,
                                 max_walls=6) if static.sum() >= 20 else []
        n_walls = len(walls)
        rad = np.hypot(X[:, 2] * 20, X[:, 3] * 20) + extra_tol
        pei, pea = build_reflection_edges(pos, rad, walls, sensor=sensor)
        for k in range(pei.shape[1]):
            s, d = int(pei[0, k]), int(pei[1, k])
            es.append(s); ed.append(d); ea.append(list(pea[k]) + rel(s, d)); phys_in[d] += 1
            fwd_in[d] += int(pea[k][3] == 0)         # forward edge = 'a real partner mirrors into this object'
    edge_index = np.asarray([es, ed], np.int64) if es else np.zeros((2, 0), np.int64)
    edge_attr = np.asarray(ea, np.float32) if ea else np.zeros((0, EDGE_DIM), np.float32)
    return {"X": X, "Y": Y, "purity": pur, "members": members, "edge_index": edge_index,
            "edge_attr": edge_attr, "phys_in": phys_in, "fwd_in": fwd_in, "n_walls": n_walls}
