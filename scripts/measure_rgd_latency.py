#!/usr/bin/env python3
"""Full per-frame latency (raw radar frame -> ghost decision) and model size.
usage: python -m scripts.measure_rgd_latency [root] [variant] [frames]     default: outputs/pagnn_paper_corrected physics 300"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/pagnn_paper_corrected"); VARIANT = sys.argv[2] if len(sys.argv) > 2 else "physics"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 300; os.environ["PAGNN_ROOT"] = str(ROOT)
from scripts import run_pagnn_paper_stage2 as r2                       # noqa: E402  (reads PAGNN_ROOT on import)
from src import stage2_training as T                                    # noqa: E402
from src.graph.reflection_hypotheses import reflection_hypotheses       # noqa: E402

T.device = lambda: torch.device("cpu")
ds = r2.RadarGhostDataset(split="val"); s1, _ = r2.make_stage1(); ck = torch.load(ROOT / "stage2_v2" / f"{VARIANT}.pth", map_location="cpu", weights_only=False); s2 = T.load(ck)
rows, warmup = [], 20
for k, i in enumerate(np.random.default_rng(0).choice(len(ds), min(N + warmup, len(ds)), replace=False)):
    raw = ds[int(i)]["features"].numpy(); t = [time.perf_counter()]
    pts, _, walls = r2.prepare_pagnn_frame(raw); t.append(time.perf_counter())
    if len(pts) < 2:
        continue
    with torch.inference_mode():
        x = torch.from_numpy(pts); e, _ = r2.build_radius_knn_graph(x, k=16, radius=4.0)
        if not e.numel():
            continue
        o = s1(r2.normalise_points(x), e); t.append(time.perf_counter())
        g = r2.build_frame_paper_graph(x, torch.sigmoid(o["target_logits"]), torch.sigmoid(o["affinity_logits"]), e, sensor=r2.SENSOR, reflectors=walls)
        if g is None or not len(g["X"]):
            continue
        h, a = reflection_hypotheses(g["centres"], g["X"][:, 2], walls, r2.SENSOR); f = torch.from_numpy
        rec = {"X": f(g["X"]), "Y": f(g["Y"]), "ranges": f(g["centres"][:, 0]), "spatial": f(g["spatial_edge_index"]), "reflection": f(g["reflection_edge_index"]),
               "consistency": f(g["physics_consistency"]), "hyp_edges": f(h), "hyp_attr": f(a)}
        t.append(time.perf_counter()); x, _, s, e, a, _ = T.collate([rec], ck["cfg"], ck["mean"], ck["std"]); s2(x, s, e, a); t.append(time.perf_counter())
    if k >= warmup:
        rows.append(np.diff(t).tolist() + [t[-1] - t[0]])
a = 1000 * np.array(rows); size = lambda m: sum(p.numel() for p in m.parameters())
res = {n: {"mean_ms": round(float(c.mean()), 3), "median_ms": round(float(np.median(c)), 3), "p95_ms": round(float(np.percentile(c, 95)), 3)}
       for n, c in zip(["preprocessing_and_reflectors", "stage1", "object_graph", "stage2", "total"], a.T)}
res.update(frames=len(a), device="cpu", threads=torch.get_num_threads(), machine=platform.processor() or platform.machine(), torch=torch.__version__,
           parameters_stage1=size(s1), parameters_stage2=size(s2), parameters_total=size(s1) + size(s2))
out = Path("outputs/rgd_stage2_v2"); out.mkdir(parents=True, exist_ok=True); (out / f"latency_{VARIANT}.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
