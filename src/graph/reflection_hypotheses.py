"""Reflection edges for 2nd- AND 3rd-order specular ghosts of a flat reflector.

The Stage 2 cache contains only the mirror-image (3rd-order) hypothesis. For object O, reflector point R and
mirror image O' the other two expected ghost positions are (Kopp et al., ITSC 2021):
    range d2 = (|SO| + |SO'|) / 2   in the direction of O  (type 1)  or in the direction of R (type 2).
Edge attributes: [exp(-residual), is_3rd, is_2nd_type2, is_2nd_type1, radial residual / 2 m,
                  lateral residual / 2 m, (v_ghost - v_object) / 5 m/s]
"""
import numpy as np

from src.geometry.pagnn_hough import mirror_across_line, reflection_point

EDGE_DIM = 7


def reflection_hypotheses(centres, velocity, reflectors, sensor, tolerance=2.0, height=None, max_height_diff=2.0):
    centres, sensor = np.asarray(centres, float), np.asarray(sensor, float)
    best = {}
    for i, c in enumerate(centres):
        for wall in reflectors:
            mirrored = mirror_across_line(c, wall)
            hit = reflection_point(sensor, mirrored, wall)
            if hit is None:
                continue
            d1, d3 = np.linalg.norm(c - sensor), np.linalg.norm(mirrored - sensor)
            u_obj, u_wall, d2 = (c - sensor) / max(d1, 1e-6), (mirrored - sensor) / max(d3, 1e-6), 0.5 * (d1 + d3)
            for kind, u, d in ((0, u_wall, d3), (1, u_wall, d2), (2, u_obj, d2)):
                delta = centres - (sensor + u * d)
                residual = np.linalg.norm(delta, axis=1)
                for j in np.flatnonzero(residual <= tolerance):
                    if j == i or (height is not None and abs(height[i] - height[j]) > max_height_diff):
                        continue
                    if (i, j, kind) in best and best[(i, j, kind)][0] >= np.exp(-residual[j]):
                        continue
                    attr = [np.exp(-residual[j]), kind == 0, kind == 1, kind == 2, (delta[j] @ u) / 2.0,
                            (delta[j] @ np.array([-u[1], u[0]])) / 2.0, (velocity[j] - velocity[i]) / 5.0]
                    best[(i, j, kind)] = attr
    if not best:
        return np.zeros((2, 0), np.int64), np.zeros((0, EDGE_DIM), np.float32)
    keys = sorted(best)
    return np.array([[k[0] for k in keys], [k[1] for k in keys]], np.int64), np.array([best[k] for k in keys], np.float32)
