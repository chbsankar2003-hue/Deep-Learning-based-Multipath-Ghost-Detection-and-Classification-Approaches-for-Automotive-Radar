#!/usr/bin/env python3
"""Add the exact occlusion score of the PAGNN paper (Ding et al. 2026, Eq. 5) to the existing graph caches of all seeds.

  python -m scripts.add_paper_occlusion [--workers 4]

o = tanh(1 - s_occ),  s_occ = min over reflectors of (u x E1) / (u x c), radar at the origin, c = cluster centre; o = 0 without
reflectors. Only the reflectors are computed again; no training, no Stage 1. Finished files are skipped.
"""
import argparse
import multiprocessing as mp
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts.improve_rgd_stage2 import ROOTS, SENSOR
from src.geometry.pagnn_hough import extract_reflectors_hough


def paper_occlusion(centres, walls, sensor=SENSOR):
    c = np.asarray(centres, float) - np.asarray(sensor, float)
    if not walls or not len(c):
        return np.zeros(len(c), np.float32)
    s = []
    for w in walls:
        u, e = np.asarray(w["direction"], float), np.asarray(w["p0"], float) - np.asarray(sensor, float)
        den = u[0] * c[:, 1] - u[1] * c[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s.append(np.where(np.abs(den) < 1e-9, np.inf, (u[0] * e[1] - u[1] * e[0]) / den))
    return np.tanh(1.0 - np.min(s, axis=0)).astype(np.float32)


def one(job):
    path, shards = job
    torch.set_num_threads(1)
    data = {p: torch.load(p, map_location="cpu", weights_only=False) for p in shards}
    todo = {p: r for p, r in data.items() if any("occlusion_paper" not in x for x in r)}
    if not todo:
        return f"{Path(path).name}: exists"
    with h5py.File(path, "r") as f:
        q = f["radar"][:]
    order = np.argsort(q["frame"], kind="stable"); cuts = np.flatnonzero(np.diff(q["frame"][order])) + 1; walls = {}
    needed = {x["frame_id"] for r in todo.values() for x in r if len(x["X"])}
    for idx in np.split(order, cuts):
        if int(q["frame"][idx[0]]) in needed:
            raw = np.column_stack([q["x_cc"][idx], q["y_cc"][idx], q["vr_sc"][idx], q["amp"][idx]]).astype(np.float32); ok = np.isfinite(raw).all(1)
            walls[int(q["frame"][idx[0]])] = extract_reflectors_hough(raw[ok, :2], raw[ok, 2], velocity_threshold=0.05)
    for p, records in todo.items():
        for x in records:
            x["occlusion_paper"] = torch.from_numpy(paper_occlusion(x["centres"], walls[x["frame_id"]])) if len(x["X"]) else torch.zeros(0)
        tmp = Path(p).with_suffix(".tmp"); torch.save(records, tmp); os.replace(tmp, p)
    return f"{Path(path).name}: {len(walls)} frames"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path.home() / "Datasets/RadarGhostDataset/original")); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); jobs = []
    for path in sorted(Path(a.data).glob("*/*.h5")):
        shards = [Path(r) / "stage2_cache_v2" / path.parent.name / f"shard_{path.stem}.pt" for r in ROOTS.values()]
        shards = [str(s) for s in shards if s.exists()]
        if shards:
            jobs.append((str(path), shards))
    if not jobs:
        raise SystemExit("No dataset files with matching caches found. Is the dataset drive mounted?")
    print(f"{len(jobs)} sequences, {a.workers} workers", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for k, line in enumerate(pool.imap_unordered(one, jobs), 1):
            print(f"{k}/{len(jobs)} {line}", flush=True)


if __name__ == "__main__":
    main()
