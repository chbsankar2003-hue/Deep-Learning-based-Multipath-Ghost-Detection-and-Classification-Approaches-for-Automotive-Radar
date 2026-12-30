#!/usr/bin/env python3
"""Rebuild the Stage 2 graph caches of ALL seeds in one pass, directly from the existing Stage 1 checkpoints.

  python -m scripts.build_rgd_cache_v2 [--workers 4] [--splits train val test]

No training happens here. Needed: <root>/stage1/best_model.pth of every seed and the Radar Ghost Dataset.
Preprocessing, walls and point graph are the same for every seed, so they are computed once per frame. One file per
sequence is written to <root>/stage2_cache_v2/<split>/; finished sequences are skipped, so the script can be restarted.
Graphs are identical to run_pagnn_paper_stage2.py; extra fields: 2nd/3rd-order reflection edges, multipath type and
point counts of each cluster (type and counts come from labels and are used for evaluation only).
"""
import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts import run_pagnn_paper_stage2 as r2
from scripts.improve_rgd_stage2 import ROOTS, SENSOR
from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.reflection_hypotheses import reflection_hypotheses


def load_stage1(root):
    model = r2.PAGNNStage1(input_channels=4, hidden_channels=64)
    model.load_state_dict(torch.load(Path(root) / "stage1/best_model.pth", map_location="cpu", weights_only=False)["model"])
    return model.eval()


def frame_records(q, models):
    """q: radar rows of one frame -> {seed: record}"""
    raw_all = np.column_stack([q["x_cc"], q["y_cc"], q["vr_sc"], q["amp"]]).astype(np.float32)
    text = np.array([RadarGhostDataset.decode_text(v) for v in q["human_readable_label"]])
    lab = RadarGhostDataset.decode_labels(q["label_id"], text)
    y_all = lab["target_label"]
    totals = [int((y_all == 1).sum()), int((y_all == 2).sum())]          # real / ghost points BEFORE any filtering
    empty = {"X": torch.zeros((0, 8)), "Y": torch.zeros(0, dtype=torch.long), "frame_id": int(q["frame"][0]), "point_totals": totals}
    raw, keep, walls = r2.prepare_pagnn_frame(raw_all)
    if len(raw) < 2:
        return {s: dict(empty) for s in models}
    y = y_all[keep]; code = (lab["bounce_type"] * 10 + lab["bounce_order"])[keep]
    points = torch.as_tensor(raw); edges, _ = r2.build_radius_knn_graph(points, k=16, radius=4.0)
    if not edges.numel():
        return {s: dict(empty) for s in models}
    out, t = {}, torch.from_numpy
    for seed, model in models.items():
        with torch.inference_mode():
            o = model(r2.normalise_points(points), edges)
        g = r2.build_frame_paper_graph(raw, torch.sigmoid(o["target_logits"]), torch.sigmoid(o["affinity_logits"]), edges,
                                       point_labels=y, sensor=SENSOR, reflectors=walls)
        if g is None or not len(g["X"]):
            out[seed] = dict(empty); continue
        e, a = reflection_hypotheses(g["centres"], g["X"][:, 2], walls, SENSOR)
        types = [int(np.bincount(code[m][y[m] == 2]).argmax()) if k == 1 else -1 for m, k in zip(g["members"], g["Y"])]
        counts = np.array([[(y[m] == c).sum() for c in (0, 1, 2)] for m in g["members"]])      # background, real, ghost
        out[seed] = {"X": t(g["X"]), "Y": t(g["Y"]), "spatial": t(g["spatial_edge_index"]).long(), "reflection": t(g["reflection_edge_index"]).long(),
                     "consistency": t(g["physics_consistency"]), "centres": t(g["centres"]), "hyp_edges": t(e), "hyp_attr": t(a),
                     "type_code": torch.tensor(types), "point_counts": t(counts), "point_totals": totals, "frame_id": int(q["frame"][0])}
    return out


def one_sequence(job):
    path, split, roots = job
    torch.set_num_threads(1); start = time.time()
    targets = {s: Path(r) / "stage2_cache_v2" / split / f"shard_{Path(path).stem}.pt" for s, r in roots.items()}
    if all(p.exists() for p in targets.values()):
        return f"[{split}] {Path(path).name}: exists"
    models = {s: load_stage1(r) for s, r in roots.items()}
    with h5py.File(path, "r") as f:
        rows = f["radar"][:]
    order = np.argsort(rows["frame"], kind="stable"); cuts = np.flatnonzero(np.diff(rows["frame"][order])) + 1
    records = {s: [] for s in roots}
    for idx in np.split(order, cuts):
        for s, r in frame_records(rows[idx], models).items():
            r["sequence"] = Path(path).name; records[s].append(r)
    for s, p in targets.items():
        p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp"); torch.save(records[s], tmp); os.replace(tmp, p)
    return f"[{split}] {Path(path).name}: {len(cuts) + 1} frames, {time.time() - start:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path.home() / "Datasets/RadarGhostDataset/original"))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"]); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    a = ap.parse_args(); roots = {s: ROOTS[s] for s in a.seeds}
    for r in roots.values():
        if not (Path(r) / "stage1/best_model.pth").exists():
            raise SystemExit(f"Missing Stage 1 checkpoint: {r}/stage1/best_model.pth")
    jobs = [(str(p), s, roots) for s in a.splits for p in sorted((Path(a.data) / s).glob("*.h5"))]
    if not jobs:
        raise SystemExit(f"No .h5 files below {a.data}. Is the dataset drive mounted?")
    print(f"{len(jobs)} sequences, {a.workers} workers", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for k, line in enumerate(pool.imap_unordered(one_sequence, jobs), 1):
            print(f"{k}/{len(jobs)} {line}", flush=True)


if __name__ == "__main__":
    main()
