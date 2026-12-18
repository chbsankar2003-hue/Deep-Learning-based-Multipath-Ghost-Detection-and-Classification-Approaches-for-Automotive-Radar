"""
End-to-end POINT-LEVEL evaluation of Stage 1 + Stage 2 on a full split.
Overwrites scripts/evaluate_stage2_graph_expanded.py.

usage: python -m scripts.evaluate_stage2_graph_expanded [stage2_checkpoint] [split] [n_frames, 0 = ALL]
  e.g. python -m scripts.evaluate_stage2_graph_expanded outputs/pagnn_stage2_physics_seed42_best.pth val 0

What it reports (all POOLED over every valid point of every frame, nothing filtered by labels):
  confusion matrix, per-class P/R/F1, ghost P/R/F1 per RANGE bin, Stage-1 ceiling for ghost points,
  parameter counts and ms/frame. Points that Stage 1 did not select are predicted 'background'.
"""
import json
import sys
import time

import numpy as np
import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.graph.object_graph import build_objects
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features
from src.models.pagnn_stage2 import PAGNNStage2

S2_PATH = sys.argv[1] if len(sys.argv) > 1 else "outputs/pagnn_stage2_spatial_expanded_best.pth"
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "val"
N_FRAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 0
TARGET_THRESHOLD, AFFINITY_THRESHOLD = 0.91, 0.40
SENSOR, EXTRA_TOL = (0.0, 0.0), 0.0          # MUST match the values in the training script
BINS = [0, 10, 20, 30, 40, 50, 1000]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
s1 = torch.load("outputs/pagnn_stage1_v2_1000frames/best_model.pth", map_location=device, weights_only=False)
stage1 = PAGNNStage1(4, s1["hidden_dim"]).to(device); stage1.load_state_dict(s1["model_state_dict"]); stage1.eval()
s2 = torch.load(S2_PATH, map_location=device, weights_only=False)
EDGE_DIM_CK, PHYSICS = s2.get("edge_dim", 3), s2.get("physics", False)
stage2 = PAGNNStage2(input_dim=s2["input_dim"], hidden_dim=s2["hidden_dim"], edge_dim=s2.get("edge_dim", 3)).to(device)
stage2.load_state_dict(s2["model_state_dict"]); stage2.eval()
n_params = [sum(p.numel() for p in m.parameters()) for m in (stage1, stage2)]
print(f"Device {device} | checkpoint {S2_PATH} | physics={PHYSICS} | params stage1/stage2 = {n_params}")

ds = RadarGhostDataset(split=SPLIT)
indices = list(range(len(ds))) if N_FRAMES == 0 else sorted(
    np.random.default_rng(0).choice(len(ds), min(N_FRAMES, len(ds)), replace=False))
cm = np.zeros((3, 3), np.int64)
cm_bin = {b: np.zeros((3, 3), np.int64) for b in range(len(BINS) - 1)}
ghost_total = ghost_selected = 0
times = []

with torch.no_grad():
    for n, idx in enumerate(indices, 1):
        s = ds[idx]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw = s["features"].to(device, dtype=torch.float32)
        labels = s["labels"]["target_label"].cpu().numpy()
        edges, _ = build_radius_knn_graph(raw, k=16, radius=4.0)
        out = stage1(normalize_radar_features(raw), edges)
        tp = torch.sigmoid(out["target_logits"]).cpu().numpy()
        ap = torch.sigmoid(out["affinity_logits"]).cpu().numpy()
        raw_np = raw.cpu().numpy()
        o = build_objects(raw_np, labels, edges.cpu().numpy(), tp, ap, TARGET_THRESHOLD, AFFINITY_THRESHOLD,
                          min_purity=None, physics=PHYSICS, sensor=SENSOR, extra_tol=EXTRA_TOL)
        pred = np.zeros(len(labels), np.int64)
        if o is not None:
            ea = torch.tensor(o["edge_attr"], device=device)[:, -EDGE_DIM_CK:]
            logits = stage2(torch.tensor(o["X"], device=device), torch.tensor(o["edge_index"], device=device), ea)
            for k, m in enumerate(o["members"]):
                pred[m] = int(logits[k].argmax())
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

        valid = labels >= 0
        rng = np.hypot(raw_np[:, 0] - SENSOR[0], raw_np[:, 1] - SENSOR[1])
        bins = np.clip(np.digitize(rng, BINS) - 1, 0, len(BINS) - 2)
        np.add.at(cm, (labels[valid], pred[valid]), 1)
        for b in range(len(BINS) - 1):
            m = valid & (bins == b)
            np.add.at(cm_bin[b], (labels[m], pred[m]), 1)
        g = labels == 2
        ghost_total += int(g.sum()); ghost_selected += int((tp[g] >= TARGET_THRESHOLD).sum())
        if n % 500 == 0:
            print(f"  {n}/{len(indices)} frames")


def prf(c, k):
    tp_, fp_, fn_ = c[k, k], c[:, k].sum() - c[k, k], c[k].sum() - c[k, k]
    p, r = tp_ / max(tp_ + fp_, 1), tp_ / max(tp_ + fn_, 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


names = ["background", "real", "ghost"]
print(f"\n=== POINT-LEVEL END-TO-END ({SPLIT}, {len(indices)} frames, {cm.sum():,} valid points) ===")
print("confusion (rows=true, cols=pred):"); [print(f"  {n:10s}", r) for n, r in zip(names, cm)]
res = {"checkpoint": S2_PATH, "split": SPLIT, "frames": len(indices), "params": n_params, "per_class": {}, "ghost_by_range": {}}
for k, nme in enumerate(names):
    p, r, f = prf(cm, k); res["per_class"][nme] = [p, r, f]
    print(f"  {nme:10s} P={p:.4f} R={r:.4f} F1={f:.4f}")
res["macro_f1"] = float(np.mean([prf(cm, k)[2] for k in range(3)]))
print(f"  macro F1 = {res['macro_f1']:.4f}   (pooled; NOT comparable to object-level numbers)")
print(f"\nGHOST BY EGO-FRAME RADIAL DISTANCE (m)   ghost points   P      R      F1")
for b in range(len(BINS) - 1):
    c = cm_bin[b]; p, r, f = prf(c, 2); lab = f"{BINS[b]}-{BINS[b+1] if BINS[b+1] < 1000 else 'inf'}"
    res["ghost_by_range"][lab] = [int(c[2].sum()), p, r, f]
    print(f"  {lab:8s} {int(c[2].sum()):12,d}   {p:.3f}  {r:.3f}  {f:.3f}")
print(f"\nStage-1 ceiling: {ghost_selected:,}/{ghost_total:,} ghost points ({ghost_selected / max(ghost_total, 1):.3f}) "
      f"are selected as targets; Stage 2 can never recover the rest.")
print(f"Pipeline time: {1000 * np.mean(times):.1f} ms/frame on {device} (includes wall extraction)")
res["stage1_ghost_ceiling"] = ghost_selected / max(ghost_total, 1); res["ms_per_frame"] = 1000 * float(np.mean(times))
out_json = S2_PATH.replace(".pth", f"_eval_{SPLIT}.json")
json.dump(res, open(out_json, "w"), indent=2); print("Saved", out_json)
