from pathlib import Path
from collections import Counter
import inspect
import json

import numpy as np
import torch

from src.datasets.vod_temporal_dataset import VoDTemporalDataset
from src.geometry.vod_reflectors import extract_reflectors

ROOT = (
    Path.home()
    / "Downloads/view_of_delft_PUBLIC(4)/radar_5frames"
)

print("=" * 85)
print("1. EXISTING PAGNN MODEL INTERFACES")
print("=" * 85)

try:
    from src.models.pagnn_stage2 import PAGNNStage2, ObjectGraphLayer

    print("PAGNNStage2 signature:")
    print(inspect.signature(PAGNNStage2))

    print("\nObjectGraphLayer signature:")
    print(inspect.signature(ObjectGraphLayer))

    model = PAGNNStage2()
    print("\nDefault model:")
    print(model)

    print("\nParameter count:", sum(p.numel() for p in model.parameters()))

except Exception as e:
    print("Stage2 inspection error:", repr(e))

print("\n" + "=" * 85)
print("2. STAGE1 MODEL INTERFACE")
print("=" * 85)

try:
    import src.models.pagnn_stage1 as stage1

    for name, obj in inspect.getmembers(stage1, inspect.isclass):
        if name.lower().startswith(("pagnn", "edge")):
            print(name, inspect.signature(obj))

except Exception as e:
    print("Stage1 inspection:", repr(e))

print("\n" + "=" * 85)
print("3. EXISTING CHECKPOINT DIMENSIONS")
print("=" * 85)

checkpoint_paths = [
    Path("outputs/pagnn_stage1_v2_1000frames/best_model.pth"),
    Path("outputs/pagnn_stage2_physics_seed42_best.pth"),
    Path("outputs/pagnn_stage2_physics_seed43_best.pth"),
    Path("outputs/pagnn_stage2_physics_seed44_best.pth"),
]

for path in checkpoint_paths:
    print("\n", path)

    if not path.exists():
        print("NOT FOUND")
        continue

    try:
        ckpt = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        print("Top-level keys:", list(ckpt)[:20])

        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))

        if isinstance(state, dict):
            for key, value in list(state.items())[:12]:
                if torch.is_tensor(value):
                    print(key, tuple(value.shape))

        for key in ["epoch", "seed", "input_dim", "edge_dim",
                    "hidden_dim", "best_score", "config"]:
            if key in ckpt:
                print(key, ckpt[key])

    except Exception as e:
        print("Checkpoint inspection error:", repr(e))

print("\n" + "=" * 85)
print("4. VOD LABEL FIELD FORMAT")
print("=" * 85)

for split in ["train", "val"]:
    ds = VoDTemporalDataset(ROOT, split=split)

    print(f"\n{split.upper()}")

    class_counts = Counter()
    field_counts = Counter()
    examples = []

    for fid in ds.frame_ids[:300]:
        for fields in ds.load_annotations(fid):
            class_counts[fields[0]] += 1
            field_counts[len(fields)] += 1

            if len(examples) < 5:
                examples.append((fid, fields))

    print("Classes:", class_counts)
    print("Number of fields per annotation:", field_counts)

    for fid, fields in examples:
        print("Example:", fid, fields)

print("\n" + "=" * 85)
print("5. TEMPORAL WINDOWS AND REFLECTOR STATISTICS")
print("=" * 85)

for split in ["train", "val"]:

    ds = VoDTemporalDataset(ROOT, split=split)

    n = min(150, len(ds))

    offset_counts = Counter()
    points_total = 0
    candidate_total = 0
    cluster_total = 0
    candidate_by_offset = Counter()

    for i in range(n):

        sample = ds[i]
        points = sample["points"].numpy()

        points_total += len(points)

        for offset, count in zip(
            *np.unique(points[:, 6], return_counts=True)
        ):
            offset_counts[int(round(offset))] += int(count)

        candidates, clusters = extract_reflectors(points)

        candidate_total += len(candidates)
        cluster_total += len(clusters)

        if len(candidates):
            for offset, count in zip(
                *np.unique(candidates[:, 6], return_counts=True)
            ):
                candidate_by_offset[int(round(offset))] += int(count)

    print(f"\n{split.upper()} — first {n} frames")
    print("Points:", points_total)
    print("Points by temporal offset:", dict(sorted(offset_counts.items())))
    print("Static candidates:", candidate_total)
    print("Candidates by temporal offset:", dict(sorted(candidate_by_offset.items())))
    print("Reflector clusters:", cluster_total)

print("\n" + "=" * 85)
print("6. CHECK AVAILABLE GRAPH AND GEOMETRY MODULES")
print("=" * 85)

for folder in ["src/models", "src/graph", "src/geometry", "src/datasets"]:
    path = Path(folder)
    print("\n", folder)

    if path.exists():
        for f in sorted(path.glob("*.py")):
            print(" ", f)

print("\n" + "=" * 85)
print("VOD INTEGRATION AUDIT COMPLETE")
print("=" * 85)
