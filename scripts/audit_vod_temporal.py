from pathlib import Path
import json
import numpy as np
from collections import Counter

BASE = Path.home() / "Downloads/view_of_delft_PUBLIC(4)"
RADAR = BASE / "radar"
ROOT = BASE / "radar_5frames"

def read_points(path):
    a = np.fromfile(path, dtype=np.float32)
    if a.size % 7:
        raise ValueError(f"Unexpected data size: {path}")
    return a.reshape(-1, 7)

def read_pose(frame_id):
    path = ROOT / "training/pose" / f"{frame_id}.json"
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                records.update(json.loads(line))
    return records

print("=" * 75)
print("1. TEMPORAL FEATURE ANALYSIS")
print("=" * 75)

ids = ["00544", "00545", "00546", "00547", "00548",
       "01312", "01313", "01314", "01315", "01316"]

for fid in ids:
    p = ROOT / "training/velodyne" / f"{fid}.bin"
    a = read_points(p)
    times, counts = np.unique(a[:, 6], return_counts=True)

    print(f"\nFrame {fid}: {len(a)} points")
    print("Time values:", len(times), "unique")
    print("Time/count samples:",
          list(zip(np.round(times[:12], 5), counts[:12])))
    print("Feature min:", np.round(a.min(axis=0), 4))
    print("Feature max:", np.round(a.max(axis=0), 4))

print("\n" + "=" * 75)
print("2. CONSECUTIVE FRAME POSE ANALYSIS")
print("=" * 75)

for fid in ids[:5]:
    records = read_pose(fid)
    print(f"\nFrame {fid}: pose keys = {list(records)}")

    for name, value in records.items():
        T = np.asarray(value, dtype=np.float64).reshape(4, 4)
        print(name,
              "translation =", np.round(T[:3, 3], 4),
              "det(R) =", round(np.linalg.det(T[:3, :3]), 5))

print("\nRelative odomToCamera transformations:")
for a, b in zip(ids[:4], ids[1:5]):
    pa, pb = read_pose(a), read_pose(b)
    if "odomToCamera" in pa and "odomToCamera" in pb:
        Ta = np.asarray(pa["odomToCamera"]).reshape(4, 4)
        Tb = np.asarray(pb["odomToCamera"]).reshape(4, 4)
        relative = np.linalg.inv(Ta) @ Tb
        print(f"{a} -> {b}")
        print("Translation:", np.round(relative[:3, 3], 5))
        print("Rotation:\n", np.round(relative[:3, :3], 5))

print("\n" + "=" * 75)
print("3. RADAR SINGLE-FRAME VS FIVE-FRAME FILES")
print("=" * 75)

for fid in ["00544", "00545", "01312"]:
    p1 = RADAR / "training/velodyne" / f"{fid}.bin"
    p5 = ROOT / "training/velodyne" / f"{fid}.bin"

    if p1.exists() and p5.exists():
        a, b = read_points(p1), read_points(p5)
        print(f"\nFrame {fid}")
        print("Single radar:", a.shape)
        print("Five-frame radar:", b.shape)
        print("Identical:", a.shape == b.shape and np.array_equal(a, b))
    else:
        print(f"{fid}: corresponding single/five-frame file missing")

print("\n" + "=" * 75)
print("4. ANNOTATION CLASS DISTRIBUTION")
print("=" * 75)

for split in ["train", "val", "test"]:
    ids_split = (
        ROOT / "ImageSets" / f"{split}.txt"
    ).read_text().split()

    classes = Counter()
    total = 0

    for fid in ids_split[:300]:
        path = ROOT / "training/label_3" / f"{fid}.txt"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            fields = line.split()
            if fields:
                classes[fields[0]] += 1
                total += 1

    print(f"\n{split}: first {min(300, len(ids_split))} frames")
    print("Annotations:", total)
    print(classes)

print("\n" + "=" * 75)
print("5. DATA AVAILABILITY")
print("=" * 75)

for folder in ["velodyne", "label_3", "pose"]:
    path = ROOT / "training" / folder
    print(folder, "files:", len(list(path.glob("*"))))

print("\nAUDIT COMPLETE")
