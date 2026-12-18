"""
Stage-1 trainer v2  ->  scripts/train_pagnn_stage1_v2.py   (needs src/metrics.py)

Fixes vs v1:  pooled (not per-frame) metrics, checkpoint chosen by VALIDATION QUALITY
(not loss), a fixed random validation subset (not the first N frames), gradient
accumulation (less noisy), a cosine LR schedule, and a history.csv for loss plots.

Smoke test (laptop CPU, ~2 min):
    python -m scripts.train_pagnn_stage1_v2 --epochs 2 --max-train-frames 200 --max-val-frames 100 --out outputs/s1v2_smoke
Real run (lab PC):
    python -m scripts.train_pagnn_stage1_v2 --epochs 30 --max-val-frames 1000 --out outputs/s1v2
"""
import argparse, csv, random
from pathlib import Path

import numpy as np
import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.metrics import BinaryCounts
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features, pagnn_stage1_loss

K, RADIUS, HIDDEN = 16, 4.0, 64


def run(ds, indices, model, opt, device, training, accum):
    model.train(training)
    tgt, aff = BinaryCounts(), BinaryCounts()
    sums = {"total_loss": 0.0, "target_loss": 0.0, "affinity_loss": 0.0}
    if training:
        opt.zero_grad(set_to_none=True)
    for step, idx in enumerate(indices, 1):
        s = ds[idx]
        raw = s["features"].to(device, dtype=torch.float32)
        ei, _ = build_radius_knn_graph(raw, k=K, radius=RADIUS)
        t = s["labels"]["stage1_target"].to(device)
        inst = s["instance_ids"].to(device)
        with torch.set_grad_enabled(training):
            out = model(normalize_radar_features(raw), ei)
            L = pagnn_stage1_loss(out, t, inst, ei)
            if training:
                (L["total_loss"] / accum).backward()
                if step % accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step(); opt.zero_grad(set_to_none=True)
        for key in sums:
            sums[key] += float(L[key].detach())
        v = t >= 0
        tgt.update((torch.sigmoid(out["target_logits"]) >= 0.5)[v].cpu().numpy(), (t == 1)[v].cpu().numpy())
        if ei.shape[1]:
            src, dst = ei
            m = (t[src] == 1) & (t[dst] == 1) & (inst[src] > 0) & (inst[dst] > 0)
            aff.update((torch.sigmoid(out["affinity_logits"]) >= 0.5)[m].cpu().numpy(),
                       (inst[src] == inst[dst])[m].cpu().numpy())
        if step % 1000 == 0:
            print(f"    {step}/{len(indices)}  loss {sums['total_loss'] / step:.4f}")
    if training and len(indices) % accum:                 # flush leftover gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    a, g = tgt.metrics(), aff.metrics()
    spec = aff.tn / max(aff.tn + aff.fp, 1)               # different-instance pairs correctly separated
    n = max(len(indices), 1)
    return {"loss": sums["total_loss"] / n, "target_loss": sums["target_loss"] / n,
            "affinity_loss": sums["affinity_loss"] / n,
            "target_p": a["precision"], "target_r": a["recall"], "target_f1": a["f1"],
            "aff_p": g["precision"], "aff_r": g["recall"], "aff_f1": g["f1"],
            "aff_sep": spec, "aff_balanced": 0.5 * (g["recall"] + spec)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-train-frames", type=int, default=0, help="0 = all frames, resampled each epoch")
    ap.add_argument("--max-val-frames", type=int, default=1000, help="fixed random subset; 0 = all")
    ap.add_argument("--out", default="outputs/pagnn_stage1_v2")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_ds, val_ds = RadarGhostDataset(split="train"), RadarGhostDataset(split="val")
    n_tr = len(train_ds) if a.max_train_frames == 0 else min(a.max_train_frames, len(train_ds))
    n_va = len(val_ds) if a.max_val_frames == 0 else min(a.max_val_frames, len(val_ds))
    val_idx = sorted(random.Random(123).sample(range(len(val_ds)), n_va))   # same subset every epoch

    model = PAGNNStage1(input_dim=4, hidden_dim=HIDDEN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    best, rows = -1.0, []

    for epoch in range(1, a.epochs + 1):
        print(f"\n===== EPOCH {epoch}/{a.epochs} (lr {sched.get_last_lr()[0]:.2e}) =====")
        tr = run(train_ds, random.sample(range(len(train_ds)), n_tr), model, opt, device, True, a.accum)
        with torch.no_grad():
            va = run(val_ds, val_idx, model, opt, device, False, a.accum)
        sched.step()
        score = va["target_f1"] + va["aff_balanced"]
        for name, m in (("TRAIN", tr), ("VAL", va)):
            print(f"{name:5s} loss {m['loss']:.4f} | target P/R/F1 {m['target_p']:.3f}/{m['target_r']:.3f}/{m['target_f1']:.3f}"
                  f" | affinity F1 {m['aff_f1']:.3f}, separation {m['aff_sep']:.3f}, balanced {m['aff_balanced']:.3f}")
        rows.append({"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}})
        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        ckpt = {"epoch": epoch, "model_state_dict": model.state_dict(), "hidden_dim": HIDDEN, "k": K,
                "radius": RADIUS, "seed": a.seed, "lr": a.lr, "train_metrics": tr, "val_metrics": va}
        torch.save(ckpt, out / f"checkpoint_epoch_{epoch:02d}.pth")
        if score > best:
            best = score; torch.save(ckpt, out / "best_model.pth")
            print(f"  -> new best (val target F1 + affinity balanced = {score:.3f})")
    print("\nDONE. Best score:", round(best, 3), "| history:", out / "history.csv")


if __name__ == "__main__":
    main()
