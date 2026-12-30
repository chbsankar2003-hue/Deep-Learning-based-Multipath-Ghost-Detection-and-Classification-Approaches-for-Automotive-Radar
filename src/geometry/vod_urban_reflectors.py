"""Wall candidates for urban VoD scenes (moving ego vehicle, 3+1D radar).

The plain Hough extractor accepts every static point close to an infinite line, so in dense urban clutter it returns
40-60 m "walls" made of unrelated points, some of them across the free lane in front of the car. Here each Hough line is
cut into contiguous pieces; a piece is kept only if it is long, dense and thin enough and does not block the ego lane.
The results are geometric candidates, not verified walls. Check them against the supervisor's annotations.
"""
import numpy as np

from src.geometry.pagnn_hough import extract_reflectors_hough

MAX_GAP = 2.0            # m, larger holes split a line
MIN_LENGTH = 3.0         # m
MIN_POINTS = 12          # five accumulated scans
MIN_DENSITY = 2.0        # static points per metre
HEIGHT = (-1.0, 4.0)     # m in the radar frame; removes points far below the road and elevation outliers
LANE = (1.0, 15.0, 1.0)  # x from, x to, |y| up to: a wall cannot stand here while the car drives


def _split(points, wall):
    """points: inliers of one infinite line -> contiguous segments"""
    t = (points - wall["centre"]) @ wall["direction"]
    order = np.argsort(t); cuts = np.flatnonzero(np.diff(t[order]) > MAX_GAP) + 1
    for idx in np.split(order, cuts):
        length = float(np.ptp(t[idx]))
        if len(idx) < MIN_POINTS or length < MIN_LENGTH or len(idx) / length < MIN_DENSITY:
            continue
        p = points[idx]; centre = p.mean(0)
        direction = np.linalg.svd(p - centre, full_matrices=False)[2][0]; u = (p - centre) @ direction
        yield {"p0": centre + u.min() * direction, "p1": centre + u.max() * direction, "centre": centre, "direction": direction,
               "normal": np.array([-direction[1], direction[0]]), "t_min": float(u.min()), "t_max": float(u.max()),
               "length": float(np.ptp(u)), "num_inliers": len(idx)}


def _blocks_lane(wall):
    s = np.linspace(0, 1, 200)[:, None]; p = wall["p0"] * (1 - s) + wall["p1"] * s
    return bool(((p[:, 0] > LANE[0]) & (p[:, 0] < LANE[1]) & (np.abs(p[:, 1]) < LANE[2])).any())


def extract_urban_reflectors(xyz, max_lines=20, max_walls=8, distance=0.3):
    """xyz: static points (all five scans, already aligned by VoD) -> list of wall segments, strongest first"""
    xyz = np.asarray(xyz, float); xy = xyz[(xyz[:, 2] > HEIGHT[0]) & (xyz[:, 2] < HEIGHT[1]), :2]
    walls, remaining = [], xy
    for _ in range(max_lines):                      # one line at a time, so points outside a kept piece stay available
        if len(remaining) < MIN_POINTS:
            break
        line = extract_reflectors_hough(remaining, np.zeros(len(remaining)), min_inliers=MIN_POINTS, max_reflectors=1, distance_threshold=distance)
        if not line:
            break
        near = np.abs((remaining - line[0]["centre"]) @ line[0]["normal"]) <= distance
        walls += [w for w in _split(remaining[near], line[0]) if not _blocks_lane(w)]
        remaining = remaining[~near]
    return sorted(walls, key=lambda w: -w["num_inliers"])[:max_walls]
