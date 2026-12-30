#!/usr/bin/env python3
"""Corrected Stage 2 on the Radar Ghost Dataset. The existing Stage 1 checkpoints are REUSED (no Stage 1 training).

Graph caches: build them with scripts/build_rgd_cache_v2.py ('augment' is the alternative if the old stage2_cache still exists).
The name old_model in --variants evaluates the already trained stage2/best_model.pth with the same data and the same metrics.

  python -m scripts.improve_rgd_stage2 diagnose          how many objects hit the zero-embedding bug (existing models)
  python -m scripts.improve_rgd_stage2 augment           add 2nd-order edges + multipath type to the caches (needs dataset)
  python -m scripts.improve_rgd_stage2 train             train all variants, all seeds (validation only)
  python -m scripts.improve_rgd_stage2 compare           validation table -> choose ONE variant here
  python -m scripts.improve_rgd_stage2 test --variants physics no_reflection     final test tables, run once
Existing checkpoints and caches are never overwritten; new files go to <root>/stage2_cache_v2 and <root>/stage2_v2.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import stage2_training as T
from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.geometry.pagnn_preprocessing import prepare_pagnn_frame
from src.graph.reflection_hypotheses import reflection_hypotheses
from src.models.pagnn_paper import PAGNNStage2

SENSOR = (3.624, 0.0)
ROOTS = {42: "outputs/pagnn_paper_corrected", 43: "outputs/pagnn_paper_seed43", 44: "outputs/pagnn_paper_seed44"}
OUT = Path("outputs/rgd_stage2_v2")


def shards(root, split, cache):
    paths = sorted((Path(root) / cache / split).glob("shard_*.pt"))
    if not paths:
        raise SystemExit(f"Missing {root}/{cache}/{split} - " + ("run scripts.build_rgd_cache_v2 first" if "v2" in cache else "original Stage 2 cache not found; use scripts.build_rgd_cache_v2"))
    return paths


def load_split(root, split, everything=False):
    records = [r for p in shards(root, split, "stage2_cache_v2") for r in torch.load(p, map_location="cpu", weights_only=False)]
    for r in records:
        r["ranges"] = (r["centres"].float() - torch.tensor(SENSOR)).norm(dim=1) if len(r["X"]) else torch.zeros(0)
    return records if everything else T.usable(records)


def load_checkpoint(root, name):
    if name != "old_model":
        path = Path(root) / "stage2_v2" / f"{name}.pth"
        return torch.load(path, map_location="cpu", weights_only=False) if path.exists() else None
    ck = torch.load(Path(root) / "stage2/best_model.pth", map_location="cpu", weights_only=False)
    return {"model": ck["model"], "cfg": T.VARIANTS["original"], "mean": ck["feature_mean"], "std": ck["feature_std"], "input_channels": 8, "epoch": ck["epoch"]}


@torch.no_grad()
def point_level(model, records, ck, threshold):
    """End-to-end on radar points: ghosts lost in preprocessing, Stage 1 or clustering count as missed."""
    if not records or "point_totals" not in records[0]:
        return {}
    ghosts, tp, fp = sum(r["point_totals"][1] for r in records), 0, 0
    records = [r for r in records if len(r["X"])]
    size = T.eval_batch(ck["cfg"])
    for k in range(0, len(records), size):
        x, _, s, e, a, _ = T.collate(records[k:k + size], ck["cfg"], ck["mean"], ck["std"])
        hit = (torch.sigmoid(model(x, s, e, a)["ghost_logits"]).cpu().double() >= threshold)
        c = torch.cat([r["point_counts"] for r in records[k:k + size]])[hit]
        tp += int(c[:, 2].sum()); fp += int(c[:, :2].sum())
    p, r = tp / max(tp + fp, 1), tp / max(ghosts, 1)
    return {"point_precision": p, "point_recall": r, "point_f1": 2 * p * r / max(p + r, 1e-12)}


def diagnose(roots):
    print("Objects without a spatial neighbour get the SAME score from the original model.\n")
    for seed, root in roots.items():
        ck = torch.load(Path(root) / "stage2/best_model.pth", map_location="cpu", weights_only=False)
        model = PAGNNStage2(8, 64); model.load_state_dict(ck["model"]); model.eval()
        for split in ("val",):
            n, g, iso, iso_g, values = 0, 0, 0, 0, []
            for p in shards(root, split, "stage2_cache"):
                for r in torch.load(p, map_location="cpu", weights_only=False):
                    y = r["Y"]; k = len(y)
                    if k == 0:
                        continue
                    lone = torch.bincount(r["spatial"][1], minlength=k) == 0
                    with torch.inference_mode():
                        pr = torch.sigmoid(model((r["X"].float() - ck["feature_mean"]) / ck["feature_std"], r["spatial"], r["reflection"], r["consistency"])["ghost_logits"])
                    ok = y >= 0
                    n += int(ok.sum()); g += int((y == 1).sum()); iso += int((ok & lone).sum()); iso_g += int(((y == 1) & lone).sum())
                    values += pr[ok & lone].tolist()
            v = np.array(values)
            print(f"seed {seed} {split}: isolated {iso:,}/{n:,} objects ({100 * iso / max(n, 1):.1f}%), isolated ghosts {iso_g:,}/{g:,} "
                  f"({100 * iso_g / max(g, 1):.1f}%); their score: min {v.min():.4f} max {v.max():.4f}" if len(v) else f"seed {seed} {split}: no isolated objects")


def augment(roots, splits):
    for split in splits:
        dataset = RadarGhostDataset(split=split)
        index = {(path.name, frame): i for i, (path, frame, _) in enumerate(dataset.samples)}
        frame_info = {}                                   # reflectors do not depend on the seed -> compute once
        for seed, root in roots.items():
            out = Path(root) / "stage2_cache_v2" / split; out.mkdir(parents=True, exist_ok=True)
            for path in shards(root, split, "stage2_cache"):
                if (out / path.name).exists():
                    continue
                records = torch.load(path, map_location="cpu", weights_only=False)
                for r in records:
                    key = (r["sequence"], r["frame_id"])
                    if key not in frame_info:
                        s = dataset[index[key]]; f = s["features"].numpy(); L = s["labels"]
                        ghost = L["target_label"].numpy() == 2
                        frame_info[key] = (prepare_pagnn_frame(f)[2], f[ghost, :2], (L["bounce_type"] * 10 + L["bounce_order"]).numpy()[ghost])
                    walls, ghost_xy, ghost_code = frame_info[key]
                    X, c = r["X"].numpy(), r["centres"].numpy()
                    e, a = reflection_hypotheses(c, X[:, 2], walls, SENSOR)
                    codes = np.full(len(X), -1)            # evaluation only: majority type of ghost points inside the cluster radius
                    for k in np.flatnonzero(r["Y"].numpy() == 1):
                        near = np.linalg.norm(ghost_xy - c[k], axis=1) <= X[k, 4] + 1e-3
                        if near.any():
                            codes[k] = np.bincount(ghost_code[near].astype(int)).argmax()
                    r["hyp_edges"], r["hyp_attr"], r["type_code"] = torch.from_numpy(e), torch.from_numpy(a), torch.from_numpy(codes)
                tmp = out / (path.name + ".tmp"); torch.save(records, tmp); tmp.rename(out / path.name)
                print(f"[{split}] seed {seed} {path.name} done", flush=True)


def coverage(records):
    total, third, every = {0: 0, 1: 0}, {0: 0, 1: 0}, {0: 0, 1: 0}
    for r in records:
        for c in (0, 1):
            m = r["Y"] == c; k = len(m); total[c] += int(m.sum())
            third[c] += int((m & (torch.bincount(r["reflection"][1], minlength=k) > 0)).sum())
            every[c] += int((m & (torch.bincount(r["hyp_edges"][1], minlength=k) > 0)).sum())
    f = lambda d, c: f"{100 * d[c] / max(total[c], 1):.1f}%"
    print(f"Objects with an incoming reflection edge:  3rd order only: ghost {f(third, 1)}, real {f(third, 0)}  |  2nd+3rd: ghost {f(every, 1)}, real {f(every, 0)}")


def run_train(roots, variants, epochs):
    for seed, root in roots.items():
        tr, va = load_split(root, "train"), load_split(root, "val"); coverage(va)
        for name in variants:
            target = Path(root) / "stage2_v2" / f"{name}.pth"
            if target.exists():
                print(f"seed {seed} {name}: exists, skipped"); continue
            print(f"\n=== seed {seed} variant {name} ===")
            best = T.train(tr, va, T.VARIANTS[name], seed, epochs)
            target.parent.mkdir(parents=True, exist_ok=True); torch.save(best, target)


def collect(roots, variants, split):
    result = {}
    for seed, root in roots.items():
        va = load_split(root, "val"); full = load_split(root, split, everything=True); te = T.usable(full)
        for name in variants:
            ck = load_checkpoint(root, name)
            if ck is None:
                continue
            model = T.load(ck)
            threshold = T.pick_threshold(*T.predict(model, va, ck["cfg"], ck["mean"], ck["std"])[:2])     # validation only
            y, p, rg = T.predict(model, te, ck["cfg"], ck["mean"], ck["std"])
            codes = np.concatenate([r["type_code"][r["Y"] >= 0].numpy() for r in te])
            result.setdefault(name, {})[seed] = {"threshold": threshold, "epoch": ck["epoch"], "all": {**T.scores(y, p, threshold), **point_level(model, full, ck, threshold)},
                "range": T.by_range(y, p, rg, threshold), "type": T.by_type(y, p, codes, threshold),
                "parameters": sum(q.numel() for q in model.parameters())}
    return result


def ms(values):
    v = [x for x in values if x is not None]
    return "-" if not v else f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}"


def table(result, split):
    keys = ["ghost_precision", "ghost_recall", "ghost_f1", "ghost_ap", "object_f1", "object_ap", "mAP", "macro_f1", "point_precision", "point_recall", "point_f1"]
    L = [f"# Radar Ghost Dataset, corrected Stage 2, split = {split}", "",
         "Object-cluster level (columns point_*: end to end on single radar points), mean ± sample std over seeds. Checkpoint: best validation ghost AP. Threshold: best validation ghost F1, then frozen.", "",
         "| variant | seeds | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for name, s in result.items():
        L.append(f"| {name} | {len(s)} | " + " | ".join(ms([r["all"].get(k) for r in s.values()]) for k in keys) + " |")
    for name, s in result.items():
        L += ["", f"## {name}: by range (m)", "", "| range | objects | ghosts | precision | recall | F1 |", "|---|---|---|---|---|---|"]
        for b in dict.fromkeys(b for r in s.values() for b in r["range"]):
            q = [r["range"][b] for r in s.values() if b in r["range"]]
            L.append(f"| {b} | {np.mean([x['objects'] for x in q]):.0f} | {np.mean([x['ghosts'] for x in q]):.0f} | " + " | ".join(ms([x[k] for x in q]) for k in keys[:3]) + " |")
        L += ["", f"## {name}: ghost recall by label code (tens digit = type, ones digit = order field; -1 = unassigned)", "", "| code | ghosts | recall |", "|---|---|---|"]
        for c in sorted({c for r in s.values() for c in r["type"]}, key=int):
            q = [r["type"][c] for r in s.values() if c in r["type"]]
            L.append(f"| {c} | {np.mean([x['ghosts'] for x in q]):.0f} | {ms([x['recall'] for x in q])} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"results_{split}.md").write_text("\n".join(L) + "\n", encoding="utf-8"); (OUT / f"results_{split}.json").write_text(json.dumps(result, indent=2))
    print("\n".join(L if split == "test" else L[:6 + len(result)])); print(f"\nSaved {OUT}/results_{split}.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["diagnose", "augment", "train", "compare", "test"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44]); ap.add_argument("--variants", nargs="+", default=list(T.VARIANTS), choices=list(T.VARIANTS) + ["old_model"])
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--roots", nargs="+", help="override the folder of each seed, same order as --seeds")
    a = ap.parse_args()
    roots = dict(zip(a.seeds, a.roots)) if a.roots else {s: ROOTS[s] for s in a.seeds}
    if a.command == "diagnose":
        diagnose(roots)
    elif a.command == "augment":
        augment(roots, a.splits)
    elif a.command == "train":
        run_train(roots, [v for v in a.variants if v != "old_model"], a.epochs)
    else:
        split = "val" if a.command == "compare" else "test"
        table(collect(roots, a.variants, split), split)


if __name__ == "__main__":
    main()
