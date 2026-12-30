import numpy as np
import torch

from scripts.add_paper_occlusion import paper_occlusion
from src.stage2_training import paper_edges

WALL = {"p0": np.array([10.0, -5.0]), "p1": np.array([10.0, 5.0]), "direction": np.array([0.0, 1.0])}


def test_occlusion_follows_equation_5():
    # wall at x = 10 m, radar at the origin: s = 10 / x_c
    o = paper_occlusion(np.array([[20.0, 0.0], [5.0, 0.0]]), [WALL], sensor=(0.0, 0.0))
    assert np.allclose(o, np.tanh([1 - 0.5, 1 - 2.0]), atol=1e-6) and o[0] > 0 > o[1]
    assert paper_occlusion(np.array([[5.0, 0.0]]), []).tolist() == [0.0]


def test_paper_edges_keep_the_nearest_ghost_position_once():
    r = {"hyp_edges": torch.tensor([[0, 0, 1], [2, 2, 0]]), "hyp_attr": torch.tensor([[0.2] + [0.0] * 6, [0.7] + [0.0] * 6, [0.5] + [0.0] * 6])}
    e, a = paper_edges(r)
    assert e.tolist() == [[0, 1], [2, 0]] and torch.allclose(a, torch.tensor([[0.7], [0.5]]))
