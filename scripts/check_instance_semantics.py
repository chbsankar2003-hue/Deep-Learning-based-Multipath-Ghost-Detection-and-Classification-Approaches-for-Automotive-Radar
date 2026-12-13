"""
Do ghost points share an instance_id with the real-object points of their source object?
This decides what the 'affinity' (same-object) target means.   Put in scripts/ and run:
    python -m scripts.check_instance_semantics
"""
import random
from collections import Counter

import numpy as np

from src.datasets.radar_ghost_dataset import RadarGhostDataset

random.seed(0)
ds = RadarGhostDataset(split="train")
frames, share, pairs = 0, Counter(), Counter()
tried = 0
while frames < 300 and tried < 6000:
    tried += 1
    s = ds[random.randrange(len(ds))]
    L, ids = s["labels"], s["instance_ids"].numpy()
    real, ghost = L["real_object"].numpy(), L["ghost_object"].numpy()
    if not ghost.any() or not real.any():
        continue
    frames += 1
    rid, gid = set(ids[real]) - {0}, set(ids[ghost]) - {0}
    share["frames"] += 1
    share["ghost ids that also appear on real points"] += len(gid & rid)
    share["ghost ids total"] += len(gid)
    share["frames: ghost ids == real ids"] += int(gid == rid and len(gid) > 0)
    share["frames with one single id overall"] += int(len(rid | gid) == 1)
    print(f"frame {s['frame_id']:4d} {s['sequence'][:28]:28s} real ids {sorted(rid)}  ghost ids {sorted(gid)}") if frames <= 8 else None
print("\nframes with both real and ghost points:", frames, "(looked at", tried, ")")
for k, v in share.items():
    print(f"  {k}: {v}")
print("\nIf ghost ids == real ids in (almost) all frames, ghosts share the instance of their source object:")
print("then 'same instance' does NOT separate real from ghost and Stage-1 affinity must be redefined.")
