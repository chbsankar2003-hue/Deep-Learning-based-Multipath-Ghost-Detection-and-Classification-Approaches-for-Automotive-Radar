import json

import numpy as np
import torch

from src.geometry.pagnn_hough import mirror_across_line
from src.graph.reflection_hypotheses import reflection_hypotheses
from src.models.pagnn_paper import PAGNNStage2
from src.models.pagnn_stage2_v2 import PAGNNStage2V2

NONE = torch.empty((2, 0), dtype=torch.long)
WALL = {"p0": np.array([0.0, 5.0]), "p1": np.array([30.0, 5.0]), "centre": np.array([15.0, 5.0]), "normal": np.array([0.0, 1.0])}


def test_original_model_gives_every_isolated_object_the_same_score_and_v2_does_not():
    x = torch.randn(6, 8)
    old = PAGNNStage2().eval()(x, NONE, NONE, torch.empty(0))["ghost_logits"]
    new = PAGNNStage2V2().eval()(x, NONE, NONE, torch.empty(0))["ghost_logits"]
    assert old.std() < 1e-6 and new.std() > 1e-4


def test_physics_reaches_an_isolated_object_with_one_reflection_edge():
    m = PAGNNStage2V2(edge_dim=1, null_option=True).eval(); x, e = torch.randn(2, 8), torch.tensor([[0], [1]])
    a, b = (m(x, NONE, e, torch.tensor([v]))["ghost_logits"] for v in (0.1, 1.0))
    assert abs(a[1] - b[1]) > 1e-6 and torch.isclose(a[0], b[0])


def test_v2_has_same_parameter_count_as_original():
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(PAGNNStage2V2()) == count(PAGNNStage2()) == 36322


def test_hypotheses_match_worked_example():
    obj, d1, d3 = np.array([20.0, 2.0]), np.hypot(20, 2), np.hypot(20, 8); d2 = (d1 + d3) / 2
    assert np.allclose(mirror_across_line(obj, WALL), [20, 8])
    centres = np.array([obj, [20, 8], np.array([20, 8]) / d3 * d2, obj / d1 * d2, [30, -15]])
    e, a = reflection_hypotheses(centres, np.zeros(5), [WALL], (0, 0), tolerance=0.05)
    found = {(int(s), int(d)): int(np.argmax(k[1:4])) for (s, d), k in zip(e.T, a)}
    assert found[(0, 1)] == 0 and found[(0, 2)] == 1 and found[(0, 3)] == 2 and not any(4 in p for p in found)


def test_vod_pipeline_end_to_end_on_synthetic_files(tmp_path, monkeypatch):
    import sys
    from scripts import run_vod_pagnn
    rng = np.random.default_rng(0); t = tmp_path / "radar" / "training"
    for d in ("velodyne", "label_3", "calib"):
        (t / d).mkdir(parents=True)
    (tmp_path / "radar/ImageSets").mkdir(); (tmp_path / "labels").mkdir()
    ids = [f"{i:05d}" for i in range(90)]
    (tmp_path / "radar/ImageSets/train.txt").write_text("\n".join(ids[:70])); (tmp_path / "radar/ImageSets/val.txt").write_text("\n".join(ids[70:]))
    for fid in ids:
        obj = np.array([rng.uniform(10, 25), rng.uniform(-2, 2)]); ghost = np.array([obj[0], 10 - obj[1]])
        block = lambda c, n, v, time: np.c_[c + rng.normal(0, .2, (n, 2)), rng.normal(0, .2, n), rng.normal(5, 3, n), np.zeros(n), rng.normal(v, .1, n), np.full(n, time)]
        wall = np.c_[rng.uniform(0, 35, 60), 5 + rng.normal(0, .05, 60), np.zeros(60), np.full(60, 9.), np.zeros((60, 2)), rng.integers(-4, 1, 60)]
        pts = np.vstack([wall, block(obj, 8, 1.5, 0), block(ghost, 5, 1.2, 0), block(np.array([15., -9.]), 6, 1.4, 0)]).astype(np.float32)
        pts.tofile(t / "velodyne" / f"{fid}.bin")
        (t / "calib" / f"{fid}.txt").write_text("Tr_velo_to_cam: 0 -1 0 0 0 0 -1 0 1 0 0 0\n")
        boxes = [obj, (15.0, -9.0)]
        (t / "label_3" / f"{fid}.txt").write_text("\n".join(f"Pedestrian {k} 0 0 0 0 0 0 2.0 2.0 2.0 {-b[1]} 1.0 {b[0]} 0 1" for k, b in enumerate(boxes)))
        g = np.zeros(len(pts), int); g[68:73] = 1
        np.savez(tmp_path / "labels" / f"{fid}.npz", ghost=g, code=g * 24)
    monkeypatch.setattr(sys, "argv", ["x", "all", "--data", str(tmp_path / "radar"), "--labels", str(tmp_path / "labels"), "--epochs", "6", "--out", str(tmp_path / "out")])
    run_vod_pagnn.main()
    result = json.loads((tmp_path / "out/seed42/stage2_physics_results.json").read_text())
    assert result["all"]["ghosts"] > 5 and result["all"]["ghost_f1"] > 0.6 and "24" in result["type"]
