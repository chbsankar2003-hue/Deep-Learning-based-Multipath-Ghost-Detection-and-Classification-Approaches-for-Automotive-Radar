import pytest
import torch

from src import stage2_training as T


def _record(n, with_edges):
    x = torch.rand(n, 8); chain = torch.stack([torch.arange(n - 1), torch.arange(1, n)])
    e = chain if with_edges else torch.zeros((2, 0), dtype=torch.long); m = e.shape[1]
    return {"X": x, "Y": torch.randint(0, 2, (n,)), "ranges": torch.rand(n), "spatial": chain[:, :1], "reflection": e, "consistency": torch.rand(m),
            "hyp_edges": e, "occlusion_paper": torch.rand(n), "hyp_attr": torch.rand(m, T.EDGE_DIM)}


@pytest.mark.parametrize("name", list(T.VARIANTS))
def test_frame_gets_the_same_score_alone_and_in_the_default_batch(name):
    torch.manual_seed(0); cfg = T.VARIANTS[name]; model = T.make_model(cfg).to(T.device()).eval()
    records = [_record(5, True), _record(4, False), _record(6, True), _record(3, False)]
    mean, std = torch.zeros(8), torch.ones(8)
    a = T.predict(model, records, cfg, mean, std)[1]; b = T.predict(model, records, cfg, mean, std, batch=1)[1]
    assert abs(a - b).max() < 1e-5
