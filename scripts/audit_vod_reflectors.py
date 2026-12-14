from pathlib import Path
import json

import numpy as np

from src.datasets.vod_temporal_dataset import VoDTemporalDataset
from src.geometry.vod_reflectors import extract_reflectors


ROOT = (
    Path.home()
    / "Downloads/view_of_delft_PUBLIC(4)/radar_5frames"
)

OUT = Path("outputs/vod")
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("VOD STATIC REFLECTOR CANDIDATE AUDIT")
print("=" * 80)

summary = {}

for split in ["train", "val", "test"]:

    ds = VoDTemporalDataset(
        ROOT,
        split=split,
        leakage_safe=True,
    )

    # Initial representative sample.
    # This is an extraction sanity check, not a full dataset result.
    n_frames = min(100, len(ds))

    total_points = 0
    total_static = 0
    total_clusters = 0

    examples = []

    for i in range(n_frames):

        sample = ds[i]
        points = sample["points"].numpy()

        candidates, clusters = extract_reflectors(points)

        total_points += len(points)
        total_static += len(candidates)
        total_clusters += len(clusters)

        if i < 5:
            examples.append({
                "frame_id": sample["frame_id"],
                "radar_points": int(len(points)),
                "static_candidates": int(len(candidates)),
                "reflector_clusters": clusters,
            })

    summary[split] = {
        "frames_examined": n_frames,
        "radar_points": total_points,
        "static_candidates": total_static,
        "reflector_clusters": total_clusters,
        "examples": examples,
    }

    print(f"\n{split.upper()}")
    print("Frames examined:", n_frames)
    print("Radar points:", total_points)
    print("Static candidates:", total_static)
    print("Reflector clusters:", total_clusters)

path = OUT / "reflector_candidate_audit.json"

path.write_text(
    json.dumps(summary, indent=2)
)

print("\nSaved:", path)
print("\nREFLECTOR AUDIT COMPLETE")
