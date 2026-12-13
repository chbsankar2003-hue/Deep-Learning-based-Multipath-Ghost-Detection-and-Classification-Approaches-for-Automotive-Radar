"""Run:  python tests/test_geometry.py     (needs only numpy; run from the repo root)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from src.geometry.mirror import mirror_point, ghost_candidates, match_tolerance
from src.geometry.reflectors import fit_walls_ransac


def test_worked_example():
    # wall y = 5, object (20, 2), sensor at origin (study guide, Section 3.2)
    g = ghost_candidates([20, 2], p0=[0, 5], n=[0, 1], v_o=[0, 5])
    assert np.allclose(g["o_mirror"], [20, 8])
    assert np.allclose(g["reflection_point"], [12.5, 5])
    assert abs(g["d_23"] - 21.541) < 1e-3 and abs(g["d_23"] - np.hypot(20, 8)) < 1e-9
    assert abs(g["d_12_22"] - 20.82) < 1e-2
    assert abs(np.degrees(g["az_r"]) - 21.80) < 0.01 and abs(np.degrees(g["az_o"]) - 5.71) < 0.01
    assert abs(g["v_11"] - 0.497) < 1e-3 and abs(g["v_23"] + 1.857) < 1e-3 and abs(g["v_2nd"] + 0.680) < 1e-3
    print("worked example OK")


def test_impossible_geometry():
    assert ghost_candidates([20, 8], p0=[0, 5], n=[0, 1]) is None      # object behind the wall
    print("impossible geometry OK")


def test_mirror_is_involution():
    x = np.random.default_rng(0).normal(size=(50, 2)) * 10
    p0, n = np.array([3.0, -2.0]), np.array([1.0, 1.0])
    assert np.allclose(mirror_point(mirror_point(x, p0, n), p0, n), x)
    print("mirror involution OK")


def test_ransac_two_walls():
    rng = np.random.default_rng(1)
    t1 = rng.uniform(0, 15, 120); w1 = np.c_[t1, 5 + rng.normal(0, 0.04, 120)]               # y = 5
    t2 = rng.uniform(-8, 6, 90);  w2 = np.c_[12 + rng.normal(0, 0.04, 90), t2]               # x = 12
    clutter = rng.uniform([-5, -10], [30, 20], (60, 2))
    walls = fit_walls_ransac(np.vstack([w1, w2, clutter]), min_inliers=30, seed=3)
    assert len(walls) >= 2
    found = sorted(abs(w["n"][1]) > 0.99 for w in walls[:2])
    assert found == [False, True], "expected one horizontal and one vertical wall"
    h = [w for w in walls if abs(w["n"][1]) > 0.99][0]
    assert abs(abs((h["p0"] - np.array([0, 5])) @ h["n"])) < 0.1
    print("RANSAC walls OK:", len(walls), "walls found")


def test_tolerance_grows_with_range():
    assert match_tolerance(40) > match_tolerance(10) > 0.3
    print("tolerance OK (20 m ->", round(float(match_tolerance(20)), 2), "m)")


if __name__ == "__main__":
    test_worked_example(); test_impossible_geometry(); test_mirror_is_involution()
    test_ransac_two_walls(); test_tolerance_grows_with_range(); print("ALL GEOMETRY TESTS PASSED")
