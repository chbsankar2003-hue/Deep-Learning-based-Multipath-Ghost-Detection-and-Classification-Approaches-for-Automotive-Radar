#!/usr/bin/env python3
"""Train paper-aligned PAGNN Stage 1 on Radar Ghost Dataset.

Run from repository root with the project's .venv activated:
  python scripts/train_pagnn_paper_stage1.py --epochs 20

The script keeps the existing experimental checkpoints untouched.
"""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.geometry.pagnn_preprocessing import prepare_pagnn_frame
from src.models.pagnn_paper import PAGNNStage1


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def normalize_features(raw: torch.Tensor) -> torch.Tensor:
    # Stable physical scaling. Applied identically in training and validation.
    x = raw.float().clone()
    x[:, 0] = x[:, 0] / 80.0
    x[:, 1] = x[:, 1] / 80.0
    x[:, 2] = x[:, 2] / 45.0
    x[:, 3] = torch.log1p(torch.clamp(x[:, 3], min=0.0))
    x[:, 3] = x[:, 3] / 20.0
    return x


def get_target_and_instance(sample):
    labels = sample["labels"]
    y = labels["stage1_target"].long().reshape(-1)
    cls = labels["target_label"].long().reshape(-1)
    ids = sample["instance_ids"].long().reshape(-1)
    return y, cls, ids


def frame_forward(model, sample, device, train):
    raw_original = sample["features"].detach().cpu().numpy()

    # Reflector detection and point filtering must be identical in training
    # and later Stage-1 inference/cache generation.
    raw_np, original_indices, _ = prepare_pagnn_frame(raw_original)

    if len(raw_np) < 2:
        return None

    raw = torch.as_tensor(raw_np, dtype=torch.float32, device=device)

    y_all, cls_all, ids_all = get_target_and_instance(sample)

    # Preserve exact alignment after filtering.
    idx = torch.as_tensor(original_indices, dtype=torch.long)
    y = y_all[idx].to(device)
    cls = cls_all[idx].to(device)
    ids = ids_all[idx].to(device)

    keep = y >= 0
    if keep.sum() < 2:
        return None

    x = normalize_features(raw)
    edge_index, _ = build_radius_knn_graph(
        raw.detach().cpu(), k=16, radius=4.0
    )
    edge_index = edge_index.to(device).long()

    if edge_index.numel() == 0:
        return None

    outputs = model(x, edge_index)

    target_logits = outputs["target_logits"].reshape(-1)
    affinity_logits = outputs["affinity_logits"].reshape(-1)

    target_gt = (y == 1).float()
    target_loss = F.binary_cross_entropy_with_logits(
        target_logits[keep], target_gt[keep]
    )

    src, dst = edge_index[0], edge_index[1]

    valid_pairs = (
        (y[src] == 1) & (y[dst] == 1)
        & ((cls[src] == 1) | (cls[src] == 2))
        & ((cls[dst] == 1) | (cls[dst] == 2))
    )

    if valid_pairs.any():
        affinity_gt = (
            (cls[src] == cls[dst])
            & (ids[src] > 0)
            & (ids[src] == ids[dst])
        ).float()

        affinity_loss = F.binary_cross_entropy_with_logits(
            affinity_logits[valid_pairs],
            affinity_gt[valid_pairs],
        )
    else:
        affinity_loss = target_loss.new_zeros(())

    loss = target_loss + affinity_loss
    return loss, target_loss.detach(), affinity_loss.detach()


@torch.no_grad()
def validate(model, dataset, indices, device, limit=0):
    model.eval()
    total_loss, n = 0.0, 0
    for ix in indices[:limit or None]:
        result = frame_forward(model, dataset[int(ix)], device, False)
        if result is not None:
            total_loss += float(result[0]); n += 1
    return total_loss / max(n, 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train-frames", type=int, default=0,
                    help="0 = all train frames; use 3000 for a quick first run")
    ap.add_argument("--max-val-frames", type=int, default=0,
                    help="0 = all validation frames")
    ap.add_argument("--output", default="outputs/pagnn_paper_corrected/stage1")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    seed_all(args.seed)
    device = torch.device("cpu")
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    train_ds = RadarGhostDataset(split="train")
    val_ds = RadarGhostDataset(split="val")
    train_idx = np.arange(len(train_ds)); val_idx = np.arange(len(val_ds))
    rng = np.random.default_rng(args.seed); rng.shuffle(train_idx)
    # Deterministic sequence/frame-level 20% validation is already provided
    # by the dataset split; do not randomly split individual frames again.
    if args.max_train_frames:
        train_idx = train_idx[:args.max_train_frames]
    if args.max_val_frames:
        val_idx = val_idx[:args.max_val_frames]

    model = PAGNNStage1(input_channels=4, hidden_channels=args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_epoch = 0
    ckpt = out / "last_checkpoint.pth"
    if args.resume and ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1

    best = float("inf")
    history = []
    for epoch in range(start_epoch, args.epochs):
        model.train()
        order = train_idx.copy(); rng.shuffle(order)
        sums = np.zeros(3, dtype=np.float64); seen = 0
        t0 = time.time()
        for step, ix in enumerate(order, 1):
            optimizer.zero_grad(set_to_none=True)
            result = frame_forward(model, train_ds[int(ix)], device, True)
            if result is None: continue
            loss, tl, al = result
            if not torch.isfinite(loss): continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            sums += [float(loss.detach()), float(tl), float(al)]
            seen += 1
            if step % 500 == 0:
                print(f"epoch={epoch+1}/{args.epochs} frames={step}/{len(order)} "
                      f"loss={sums[0]/max(seen,1):.4f}", flush=True)

        val_loss, val_n = validate(model, val_ds, val_idx, device, args.max_val_frames)
        train_loss = float(sums[0] / max(seen, 1))
        record = {"epoch": epoch+1, "train_loss": train_loss,
                  "val_loss": val_loss, "train_frames": seen,
                  "val_frames": val_n, "seconds": time.time()-t0}
        history.append(record)
        print(json.dumps(record), flush=True)
        state = {"epoch": epoch, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "args": vars(args)}
        torch.save(state, ckpt)
        if val_loss < best:
            best = val_loss
            torch.save(state, out / "best_model.pth")
        (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"BEST_CHECKPOINT={out/'best_model.pth'}")
    print(f"LAST_CHECKPOINT={ckpt}")


if __name__ == "__main__":
    main()
