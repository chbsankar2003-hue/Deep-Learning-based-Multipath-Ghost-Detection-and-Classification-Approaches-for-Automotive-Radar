from collections import Counter
from src.datasets.radar_ghost_dataset import RadarGhostDataset

for split, limit in [("train", 5000), ("val", 1000)]:
    print(f"\n========== {split.upper()} FIRST {limit} FRAMES ==========")

    ds = RadarGhostDataset(split=split)
    counts = Counter()
    frames_with_ghosts = 0
    frames_without_ghosts = 0

    for i in range(min(limit, len(ds))):
        sample = ds[i]
        targets = sample["labels"]["stage1_target"]
        counts.update(targets.tolist())

        if (targets == 1).any():
            frames_with_ghosts += 1
        else:
            frames_without_ghosts += 1

    total = sum(counts.values())
    print("Points:", f"{total:,}")
    print("Ignored:", f"{counts[-1]:,}")
    print("Negative:", f"{counts[0]:,}")
    print("Ghost:", f"{counts[1]:,}")
    print("Ghost percentage:", f"{100*counts[1]/max(total,1):.4f}%")
    print("Frames containing ghosts:", frames_with_ghosts)
    print("Frames without ghosts:", frames_without_ghosts)
