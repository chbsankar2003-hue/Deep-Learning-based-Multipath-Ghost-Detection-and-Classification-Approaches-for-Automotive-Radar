"""
Where are ghost points lost?  (inference only, no training)       -> scripts/diagnose_ghost_funnel.py
usage: PAGNN_ROOT=outputs/pagnn_paper_corrected python -m scripts.diagnose_ghost_funnel [split=val] [stage2_threshold] [n_frames=800]
Use VALIDATION for the diagnosis (do not look at test while designing changes); take the threshold from the validation selection.
Funnel per ghost point, by multipath order:  all -> survives preprocessing -> Stage-1 target -> sits in a cluster labelled
GHOST / labelled REAL (absorbed) -> cluster predicted ghost.  Also: share of ghost vs real objects that receive a reflection edge.
"""
import json, sys
from collections import defaultdict
import numpy as np
import torch
from scripts import run_pagnn_paper_stage2 as r2

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
N = int(sys.argv[3]) if len(sys.argv) > 3 else 800
GROUP = {24: "3rd order (mirror image)", 12: "2nd order, type 1", 22: "2nd order, type 2"}
ds = r2.RadarGhostDataset(split=SPLIT)
s1, _ = r2.make_stage1()
ck = torch.load(r2.STAGE2_ROOT / "best_model.pth", map_location="cpu", weights_only=False)
s2 = r2.create_stage2(); s2.load_state_dict(ck["model"]); s2.eval()
mean, std = ck["feature_mean"], ck["feature_std"]
stages = ["all", "kept_by_preprocessing", "stage1_target", "in_cluster_labelled_ghost", "absorbed_in_real_cluster", "cluster_predicted_ghost"]
F = defaultdict(lambda: dict.fromkeys(stages, 0)); cover = {"ghost": [0, 0], "real": [0, 0]}; no_walls = 0; frames = 0
idxs = np.random.default_rng(0).choice(len(ds), min(N, len(ds)), replace=False)
with torch.inference_mode():
    for i in idxs:
        s = ds[int(i)]
        lab = torch.as_tensor(s["labels"]["target_label"]).long().numpy()
        code = (torch.as_tensor(s["labels"]["bounce_type"]).long() * 10 + torch.as_tensor(s["labels"]["bounce_order"]).long()).numpy()
        raw_np, keep_idx, refl = r2.prepare_pagnn_frame(s["features"].float().cpu().numpy())
        no_walls += int(len(refl) == 0); frames += 1
        ghost_pts = np.flatnonzero(lab == 2)
        pos = np.full(len(lab), -1); pos[keep_idx] = np.arange(len(keep_idx))
        name = lambda p: GROUP.get(int(code[p]), "other / unknown")
        for p in ghost_pts:
            F[name(p)]["all"] += 1; F[name(p)]["kept_by_preprocessing"] += int(pos[p] >= 0)
        if len(raw_np) < 2:
            continue
        raw = torch.as_tensor(raw_np, dtype=torch.float32)
        edges, _ = r2.build_radius_knn_graph(raw, k=16, radius=4.0)
        if edges.numel() == 0:
            continue
        out = s1(r2.normalise_points(raw), edges)
        tp, ap = torch.sigmoid(out["target_logits"]).numpy(), torch.sigmoid(out["affinity_logits"]).numpy()
        g = r2.build_frame_paper_graph(raw=raw_np, target_prob=tp, affinity_prob=ap, edge_index=edges.numpy(),
                                       point_labels=lab[keep_idx], sensor=r2.SENSOR, reflectors=refl)
        obj_of = np.full(len(raw_np), -1)
        if g is not None:
            for k, m in enumerate(g["members"]):
                obj_of[m] = k
            rec = {"X": torch.from_numpy(g["X"]), "spatial": torch.from_numpy(g["spatial_edge_index"]).long(),
                   "reflection": torch.from_numpy(g["reflection_edge_index"]).long(), "consistency": torch.from_numpy(g["physics_consistency"])}
            prob = torch.sigmoid(r2.forward_record(s2, rec, mean, std)).numpy()
            has_in = np.zeros(len(g["Y"]), bool); has_in[g["reflection_edge_index"][1]] = True
            for k, y in enumerate(g["Y"]):
                if y >= 0:
                    cover["ghost" if y == 1 else "real"][0] += int(has_in[k]); cover["ghost" if y == 1 else "real"][1] += 1
        for p in ghost_pts:
            q = pos[p]
            if q < 0:
                continue
            e = F[name(p)]; e["stage1_target"] += int(tp[q] >= 0.5)
            k = obj_of[q]
            if k >= 0:
                e["in_cluster_labelled_ghost"] += int(g["Y"][k] == 1); e["absorbed_in_real_cluster"] += int(g["Y"][k] == 0)
                e["cluster_predicted_ghost"] += int(prob[k] >= THR)
print(f"\nFUNNEL on {SPLIT}, {frames} frames, Stage-2 threshold {THR}  (percent of ALL ghost points of that order)\n")
print(f"{'order':26s} {'points':>7s}" + "".join(f"{s[:14]:>16s}" for s in stages[1:]))
for nm, e in sorted(F.items(), key=lambda kv: -kv[1]["all"]):
    print(f"{nm:26s} {e['all']:7d}" + "".join(f"{100 * e[s] / max(e['all'], 1):15.1f}%" for s in stages[1:]))
print(f"\nObjects receiving >=1 incoming reflection edge: ghost {cover['ghost'][0]}/{cover['ghost'][1]}, real {cover['real'][0]}/{cover['real'][1]}")
print(f"Frames with NO reflector found: {no_walls}/{frames}")
json.dump({"funnel": F, "coverage": cover, "frames": frames, "frames_without_reflector": no_walls},
          open(r2.ROOT / f"ghost_funnel_{SPLIT}.json", "w"), indent=2, default=int)
