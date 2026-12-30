#!/usr/bin/env python3
"""PAGNN on View-of-Delft (3+1D radar, moving ego vehicle).

  python -m scripts.run_vod_pagnn check    --data <radar_5frames> [--labels <dir>]     works WITHOUT ghost labels
  python -m scripts.run_vod_pagnn all      --data <radar_5frames> --labels <dir> --seed 42
Steps of 'all': stage1 -> prepare (object graphs) -> stage2 -> evaluate. Output: outputs/vod_pagnn/seed<seed>/
Adaptation to 3+1D: z is an input of Stage 1, mean height and height extent are two extra object features, and a
reflection edge requires similar height (a vertical wall does not change z). VoD publishes no test labels, so by default
the last part of the TRAIN list is used for model selection and the official val split is the held-out evaluation set.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src import stage2_training as T
from src.datasets.vod_ghost_dataset import SENSOR, VoDGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.graph.pagnn_paper_graph import build_frame_paper_graph
from src.graph.reflection_hypotheses import reflection_hypotheses
from src.models.pagnn_paper import PAGNNStage1
from src.models.pagnn_stage2_v2 import add_self_loops

SCALE = torch.tensor([50.0, 50.0, 5.0, 15.0, 30.0])     # x, y, z [m], compensated velocity [m/s], RCS [dBsm]


def point_graph(raw):
    edges, _ = build_radius_knn_graph(torch.from_numpy(raw[:, [0, 1, 3, 4]]), k=16, radius=4.0)
    return add_self_loops(edges.long(), len(raw))        # isolated points keep their own features


def blocks(n, holdout=0.15):
    """Contiguous model-selection block, with a 5-frame gap because each file accumulates 5 scans."""
    cut = int(n * (1 - holdout))
    return list(range(cut - 5)), list(range(cut, n))


def stage1_loss(model, s):
    raw = s["raw"]
    if len(raw) < 2 or not (s["label"] >= 0).any():
        return None
    e = point_graph(raw); out = model(torch.from_numpy(raw) / SCALE, e)
    y, inst = torch.from_numpy(s["label"]).long(), torch.from_numpy(s["instance"]); m = y >= 0
    loss = F.binary_cross_entropy_with_logits(out["target_logits"][m], (y[m] > 0).float())
    pair = (e[0] != e[1]) & (y[e[0]] > 0) & (y[e[1]] > 0)
    if pair.any():
        same = (y[e[0]] == y[e[1]]) & (inst[e[0]] == inst[e[1]])
        loss = loss + F.binary_cross_entropy_with_logits(out["affinity_logits"][pair], same[pair].float())
    return loss


def train_stage1(ds, out, seed, epochs):
    T.seed_all(seed); tr, sel = blocks(len(ds)); rng = np.random.default_rng(seed)
    print("Loading frames ..."); frames = [ds[i] for i in range(len(ds))]
    model = PAGNNStage1(input_channels=5); opt = torch.optim.Adam(model.parameters(), lr=1e-3); best = np.inf
    for ep in range(1, epochs + 1):
        model.train(); losses = []; t0 = time.time()
        for i in rng.permutation(tr):
            loss = stage1_loss(model, frames[i])
            if loss is None:
                continue
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); losses.append(float(loss))
        model.eval()
        with torch.no_grad():
            v = [float(l) for i in sel if (l := stage1_loss(model, frames[i])) is not None]
        val = float(np.mean(v)); print(f"stage1 epoch {ep}/{epochs} train {np.mean(losses):.4f} selection {val:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if val < best:
            best = val; torch.save({"model": model.state_dict(), "epoch": ep, "val_loss": val}, out / "stage1.pth")


def object_graph(model, s):
    raw = s["raw"]
    if len(raw) < 2:
        return None
    e = point_graph(raw)
    with torch.inference_mode():
        o = model(torch.from_numpy(raw) / SCALE, e)
    g = build_frame_paper_graph(raw[:, [0, 1, 3, 4]], torch.sigmoid(o["target_logits"]).numpy(), torch.sigmoid(o["affinity_logits"]).numpy(),
                                e.numpy(), point_labels=s["label"], sensor=SENSOR, reflectors=s["walls"])
    if g is None or not len(g["X"]):
        return None
    z = np.array([[raw[m, 2].mean(), np.ptp(raw[m, 2])] for m in g["members"]], np.float32)
    h, a = reflection_hypotheses(g["centres"], g["X"][:, 2], s["walls"], SENSOR, height=z[:, 0])
    codes = [int(np.bincount(c).argmax()) if y == 1 and len(c := s["code"][m][(s["label"][m] == 2) & (s["code"][m] >= 0)]) else -1 for m, y in zip(g["members"], g["Y"])]
    t = torch.from_numpy
    return {"X": torch.cat([t(g["X"]), t(z)], 1), "Y": t(g["Y"]), "spatial": t(g["spatial_edge_index"]).long(), "reflection": t(g["reflection_edge_index"]).long(),
            "consistency": t(g["physics_consistency"]), "hyp_edges": t(h), "hyp_attr": t(a), "type_code": torch.tensor(codes),
            "ranges": t(np.linalg.norm(g["centres"], axis=1)), "frame_id": s["frame_id"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "stage1", "prepare", "stage2", "evaluate", "all"])
    ap.add_argument("--data", default=str(Path.home() / "Datasets/View-of-Delft/view_of_delft_PUBLIC(4)/radar_5frames")); ap.add_argument("--labels")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--reflection", choices=["all", "none"], default="all"); ap.add_argument("--out", default="outputs/vod_pagnn"); ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args(); out = Path(a.out) / f"seed{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    data = {s: VoDGhostDataset(a.data, s, a.labels) for s in ("train", "val")}
    if a.max_frames:
        for d in data.values():
            d.base.frame_ids = d.base.frame_ids[:a.max_frames]
    if a.command == "check":
        for split, d in data.items():
            c, walls, pts = Counter(), 0, 0
            for i in np.linspace(0, len(d) - 1, min(200, len(d))).astype(int):
                s = d[i]; c.update(s["label"].tolist()); walls += len(s["walls"]); pts += len(s["raw"])
            k = min(200, len(d)); print(f"{split}: {len(d)} frames; per frame: {pts / k:.1f} moving points, {walls / k:.2f} walls; point labels "
                                        f"background {c[0]}, real {c[1]}, ghost {c[2]}, ignored {c[-1]}")
        return
    if not a.labels:
        raise SystemExit("Training needs --labels <folder with the supervisor's multipath labels>. Without them only 'check' is possible.")
    cfg = dict(self_loops=True, log_amp=False, reflection=a.reflection, shuffle=True); name = f"stage2_{'physics' if a.reflection == 'all' else 'no_reflection'}.pth"
    if a.command in ("stage1", "all"):
        train_stage1(data["train"], out, a.seed, a.epochs)
    if a.command in ("prepare", "all"):
        model = PAGNNStage1(input_channels=5); model.load_state_dict(torch.load(out / "stage1.pth", weights_only=False)["model"]); model.eval()
        for split, d in data.items():
            torch.save([object_graph(model, d[i]) for i in range(len(d))], out / f"graphs_{split}.pt"); print("graphs:", split)
    if a.command in ("stage2", "evaluate", "all"):
        g = {s: torch.load(out / f"graphs_{s}.pt", weights_only=False) for s in data}; tr, sel = blocks(len(g["train"]))
        pick = lambda ids: T.usable([g["train"][i] for i in ids if g["train"][i] is not None]); sel = pick(sel)
        if a.command != "evaluate":
            torch.save(T.train(pick(tr), sel, cfg, a.seed, a.epochs), out / name)
        ck = torch.load(out / name, weights_only=False); model = T.load(ck); held = T.usable([r for r in g["val"] if r is not None])
        thr = T.pick_threshold(*T.predict(model, sel, ck["cfg"], ck["mean"], ck["std"])[:2]); y, p, rg = T.predict(model, held, ck["cfg"], ck["mean"], ck["std"])
        codes = np.concatenate([r["type_code"][r["Y"] >= 0].numpy() for r in held])
        res = {"threshold": thr, "all": T.scores(y, p, thr), "range": T.by_range(y, p, rg, thr), "type": T.by_type(y, p, codes, thr)}
        (out / name.replace(".pth", "_results.json")).write_text(json.dumps(res, indent=2)); print(json.dumps(res["all"], indent=2))


if __name__ == "__main__":
    main()
