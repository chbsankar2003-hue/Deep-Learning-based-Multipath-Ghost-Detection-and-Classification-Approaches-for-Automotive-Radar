import numpy as np

from scripts.analyse_temporal_consistency import link
from src.geometry.vod_urban_reflectors import extract_urban_reflectors


def _line(x0, x1, y, n):
    return np.column_stack([np.linspace(x0, x1, n), np.full(n, y), np.zeros(n)])


def test_gap_splits_a_line_and_free_lane_is_not_a_wall():
    walls = extract_urban_reflectors(np.vstack([_line(5, 15, 6, 50), _line(30, 40, 6, 50), _line(2, 14, 0, 60)]))
    assert sorted(round(w["length"]) for w in walls) == [10, 10]
    assert all(abs(w["centre"][1] - 6) < 0.1 for w in walls)


def test_sparse_points_are_no_wall():
    assert extract_urban_reflectors(_line(5, 45, 6, 20)) == []


def test_tracks_bridge_a_short_gap():
    frames = [(i, np.array([[0.2 * i, 5.0]]), [True]) for i in range(10) if i != 4]
    assert [len(t) for t in link(frames)] == [9]
