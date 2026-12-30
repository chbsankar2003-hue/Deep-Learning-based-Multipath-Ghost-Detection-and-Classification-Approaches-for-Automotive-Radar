#!/usr/bin/env python3
"""Optional step 7: temporal consistency of the multipath trajectories, per source object class (Radar Ghost Dataset).

  python -m scripts.analyse_temporal_consistency --variant physics --split val          (test only once, at the end)

Clusters are linked over consecutive frames (100 ms) by nearest neighbour with a constant-velocity prediction.
  annotated trajectories: linked clusters whose LABEL is ghost  -> how continuously does the model find them?
  predicted trajectories: linked clusters PREDICTED as ghost    -> how long are they and how many are real ghosts?
The class of the source object (pedestrian / cyclist) is given by the sequence name.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.improve_rgd_stage2 import OUT, ROOTS, load_checkpoint, load_split
from src import stage2_training as T

GATE, MAX_GAP = 1.5, 2                  # metres to the predicted position; missing frames that may be bridged


def link(frames):
    """frames: list of (frame_id, positions [N,2], payload list) -> list of tracks [(frame_id, position, payload), ...]"""
    done, active = [], []
    for fid, pos, payload in frames:
        still = [t for t in active if fid - t[-1][0] <= MAX_GAP + 1]
        done += [t for t in active if fid - t[-1][0] > MAX_GAP + 1]; active = still
        pairs = []
        for i, t in enumerate(active):
            v = (t[-1][1] - t[-2][1]) / (t[-1][0] - t[-2][0]) if len(t) > 1 else np.zeros(2)
            for j, p in enumerate(pos):
                d = float(np.linalg.norm(p - t[-1][1] - v * (fid - t[-1][0])))
                if d <= GATE:
                    pairs.append((d, i, j))
        used_t, used_p = set(), set()
        for _, i, j in sorted(pairs):
            if i not in used_t and j not in used_p:
                used_t.add(i); used_p.add(j); active[i].append((fid, pos[j], payload[j]))
        active += [[(fid, pos[j], payload[j])] for j in range(len(pos)) if j not in used_p]
    return done + active


@torch.no_grad()
def sequences(records, ck, model, threshold):
    out = {}
    size = T.eval_batch(ck["cfg"])
    for k in range(0, len(records), size):
        part = records[k:k + size]; x, _, s, e, a, _ = T.collate(part, ck["cfg"], ck["mean"], ck["std"])
        p = torch.sigmoid(model(x, s, e, a)["ghost_logits"]).cpu().double().numpy(); at = 0
        for r in part:
            n = len(r["X"]); out.setdefault(r["sequence"], []).append((r["frame_id"], r["centres"].numpy().astype(float), r["Y"].numpy(), p[at:at + n] >= threshold)); at += n
    return {k: sorted(v, key=lambda f: f[0]) for k, v in out.items()}


def summary(seqs):
    result = {}
    for name in ("pedestrian", "cyclist"):
        chosen = [f for s, f in seqs.items() if ("_ped_" in s) == (name == "pedestrian")]
        truth = [t for f in chosen for t in link([(i, c[y == 1], list(h[y == 1])) for i, c, y, h in f])]
        found = [t for f in chosen for t in link([(i, c[h], list(y[h])) for i, c, y, h in f])]
        long = [np.array([x[2] for x in t], bool) for t in truth if len(t) >= 5]
        size = np.array([len(t) for t in found]) if found else np.zeros(0)
        clean = [np.mean([x[2] == 1 for x in t]) for t in found if len(t) >= 5]
        frames = sum(map(len, long))
        result[name] = {"sequences": len(chosen), "annotated_tracks_min5": len(long),
                        "frames_detected_in_track": float(np.mean([d.mean() for d in long])) if long else None,
                        "tracks_always_detected": float(np.mean([d.all() for d in long])) if long else None,
                        "decision_flips_per_10_frames": float(10 * sum(int((d[1:] != d[:-1]).sum()) for d in long) / frames) if frames else None,
                        "predicted_tracks": len(found), "single_frame_tracks": float((size == 1).mean()) if len(size) else None,
                        "median_length_min2": float(np.median(size[size > 1])) if (size > 1).any() else None,
                        "true_ghost_share_in_tracks_min5": float(np.mean(clean)) if clean else None}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="physics"); ap.add_argument("--split", choices=["val", "test"], default="val"); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = ap.parse_args(); per_seed = {}
    for seed in a.seeds:
        ck = load_checkpoint(ROOTS[seed], a.variant)
        if ck is None:
            raise SystemExit(f"No {a.variant} model for seed {seed}. Train first.")
        model = T.load(ck); threshold = T.pick_threshold(*T.predict(model, load_split(ROOTS[seed], "val"), ck["cfg"], ck["mean"], ck["std"])[:2])
        per_seed[seed] = summary(sequences([r for r in load_split(ROOTS[seed], a.split, everything=True) if len(r["X"])], ck, model, threshold))
    lines = [f"# Temporal consistency, Radar Ghost Dataset, {a.variant}, split = {a.split}", "", "Mean ± sample std over seeds. Tracks: nearest neighbour, constant velocity, "
             f"{GATE} m gate, up to {MAX_GAP} missing frames.", "", "| measure | pedestrian | cyclist |", "|---|---|---|"]
    for key in next(iter(per_seed.values()))["pedestrian"]:
        cells = []
        for cls in ("pedestrian", "cyclist"):
            v = [per_seed[s][cls][key] for s in per_seed if per_seed[s][cls][key] is not None]
            cells.append("-" if not v else f"{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}")
        lines.append(f"| {key} | {cells[0]} | {cells[1]} |")
    OUT.mkdir(parents=True, exist_ok=True); name = OUT / f"temporal_{a.variant}_{a.split}"
    Path(f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8"); Path(f"{name}.json").write_text(json.dumps(per_seed, indent=2))
    print("\n".join(lines)); print(f"\nSaved {name}.md")


if __name__ == "__main__":
    main()
