"""
Overfit test: can Stage 1 memorise ~20 training frames?  Works on a CPU laptop.

Put in scripts/overfit_test_stage1.py, run from the repo root (venv active):
    python -m scripts.overfit_test_stage1

Pass criterion: pooled target F1 and affinity F1 on these SAME frames climb towards
0.9+. If they stay near 0 (or the affinity F1 never changes), the problem is a bug,
the labels, or the input scaling - not 'too little training data'.
"""
import argparse
import random

import numpy as np
import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features, pagnn_stage1_loss


def prf(pred, act):
    tp, fp, fn = int((pred & act).sum()), int((pred & ~act).sum()), int((~pred & act).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    ds = RadarGhostDataset(split="train")
    picked, tried = [], 0
    while len(picked) < a.frames and tried < 5000:      # only frames that contain positives
        s = ds[random.randrange(len(ds))]; tried += 1
        if (s["labels"]["stage1_target"] == 1).any():
            raw = s["features"].float()
            ei, _ = build_radius_knn_graph(raw, k=16, radius=4.0)
            picked.append((normalize_radar_features(raw), ei, s))
    print(f"Using {len(picked)} frames with positive points (looked at {tried})")

    model = PAGNNStage1(input_dim=4, hidden_dim=64)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    def evaluate():
        tp = [0, 0, 0]; T = []; Aff = []
        model.eval()
        with torch.no_grad():
            for x, ei, s in picked:
                out = model(x, ei); t = s["labels"]["stage1_target"]; inst = s["instance_ids"]
                v = t >= 0
                T.append(((torch.sigmoid(out["target_logits"]) >= 0.5)[v].numpy(), (t == 1)[v].numpy()))
                if ei.shape[1]:
                    src, dst = ei
                    m = (t[src] == 1) & (t[dst] == 1) & (inst[src] > 0) & (inst[dst] > 0)
                    Aff.append(((torch.sigmoid(out["affinity_logits"]) >= 0.5)[m].numpy(),
                                (inst[src] == inst[dst])[m].numpy()))
        model.train()
        f = lambda L: prf(np.concatenate([p for p, _ in L]), np.concatenate([q for _, q in L])) if L else (0, 0, 0)
        # trivial-solution guards
        tb = float(np.concatenate([q for _, q in T]).mean())
        if Aff:
            ap_, aq = np.concatenate([p for p, _ in Aff]), np.concatenate([q for _, q in Aff])
            ab, spec = float(aq.mean()), float((~ap_[~aq]).mean()) if (~aq).any() else float("nan")
        else:
            ab = spec = float("nan")
        return f(T), f(Aff), tb, ab, spec

    for step in range(1, a.steps + 1):
        x, ei, s = random.choice(picked)
        out = model(x, ei)
        loss = pagnn_stage1_loss(out, s["labels"]["stage1_target"], s["instance_ids"], ei)["total_loss"]
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        if step % 50 == 0 or step == 1:
            (tp_, tr_, tf_), (ap_, ar_, af_), tb, ab, spec = evaluate()
            print(f"step {step:4d} loss {loss.item():.4f} | target P/R/F1 {tp_:.2f}/{tr_:.2f}/{tf_:.2f} "
                  f"| affinity P/R/F1 {ap_:.2f}/{ar_:.2f}/{af_:.2f}")
            if step == 1:
                print(f"   base rates: target positives {tb:.3f} (precision <= this = chance), "
                      f"affinity same-instance pairs {ab:.3f}")
            print(f"   different-instance pairs correctly separated: {spec:.2f}  "
                  f"(all-same-instance predictor gets F1 {2*ab/(1+ab):.2f} and separation 0.00)")


if __name__ == "__main__":
    main()
