from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

from src.datasets.vod_temporal_dataset import VoDTemporalDataset


ROOT = (
    Path.home()
    / "Downloads/view_of_delft_PUBLIC(4)/radar_5frames"
)

print("=" * 80)
print("VOD LEAKAGE-SAFE TEMPORAL DATASET AUDIT")
print("=" * 80)

datasets = {}

for split in ["train", "val", "test"]:

    ds = VoDTemporalDataset(ROOT, split=split, leakage_safe=True)
    datasets[split] = ds

    original_points = 0
    retained_points = 0
    removed_points = 0

    offset_before = Counter()
    offset_after = Counter()

    missing_files = 0

    for frame_id in ds.frame_ids:

        try:
            raw = ds.load_raw_points(frame_id)
        except FileNotFoundError:
            missing_files += 1
            continue

        original_points += len(raw)

        for offset, count in zip(
            *np.unique(raw[:, 6], return_counts=True)
        ):
            offset_before[int(round(offset))] += int(count)

        filtered, stats = ds.filter_temporal_leakage(
            frame_id,
            raw,
        )

        retained_points += stats["retained"]
        removed_points += stats["removed"]

        for offset, count in zip(
            *np.unique(filtered[:, 6], return_counts=True)
        ):
            offset_after[int(round(offset))] += int(count)

    print(f"\n{split.upper()}")
    print("-" * 60)
    print("Frames:", len(ds))
    print("Missing radar files:", missing_files)
    print("Original points:", original_points)
    print("Retained points:", retained_points)
    print("Removed cross-split points:", removed_points)

    percentage = (
        100.0 * removed_points / original_points
        if original_points else 0
    )

    print(f"Removed percentage: {percentage:.4f}%")

    print("Temporal offsets before filtering:", dict(sorted(offset_before.items())))
    print("Temporal offsets after filtering: ", dict(sorted(offset_after.items())))


print("\n" + "=" * 80)
print("2. CHECK THAT EVERY RETAINED SOURCE FRAME BELONGS TO ITS SPLIT")
print("=" * 80)

for split, ds in datasets.items():

    violations = []

    for frame_id in ds.frame_ids:

        raw = ds.load_raw_points(frame_id)

        filtered, _ = ds.filter_temporal_leakage(
            frame_id,
            raw,
        )

        current_id = int(frame_id)

        for offset in np.unique(filtered[:, 6]):

            source_id = current_id + int(round(offset))
            source_name = f"{source_id:05d}"

            if source_name not in ds.split_ids:
                violations.append(
                    (frame_id, int(round(offset)), source_name)
                )

    print(
        f"{split}: "
        f"{len(violations)} temporal leakage violations"
    )

    if violations:
        print("Examples:", violations[:10])


print("\n" + "=" * 80)
print("3. SAMPLE CHECK")
print("=" * 80)

for split in ["train", "val", "test"]:

    ds = datasets[split]

    sample = ds[0]

    points = sample["points"].numpy()

    print(f"\n{split}: frame {sample['frame_id']}")
    print("Point shape:", points.shape)
    print("Feature names:", ds.__class__.__module__)
    print("Temporal offsets:", np.unique(points[:, 6]))
    print("Filter statistics:", sample["filter_stats"])
    print("Annotations:", len(sample["annotations"]))
    print("Pose keys:", list(sample["poses"]))

    if len(points):
        print(
            "Compensated velocity range:",
            np.round(
                [
                    points[:, 5].min(),
                    points[:, 5].max(),
                ],
                3,
            ),
        )

print("\nTEMPORAL AUDIT COMPLETE")
