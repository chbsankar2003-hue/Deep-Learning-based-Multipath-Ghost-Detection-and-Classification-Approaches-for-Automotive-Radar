from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from collections import defaultdict

BASE = Path.home() / "Datasets/View-of-Delft/view_of_delft_PUBLIC(4)"
ROOT = BASE / "radar_5frames"
SINGLE = BASE / "radar"

def points(path):
    a = np.fromfile(path, dtype=np.float32)
    if a.size % 7:
        raise ValueError(f"Unexpected point format: {path}, values={a.size}")
    return a.reshape(-1, 7)

def pose(fid):
    path = ROOT / "training/pose" / f"{fid}.json"
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                out.update(json.loads(line))
    return np.asarray(out["odomToCamera"], dtype=np.float64).reshape(4, 4)

def compare(name, source_xyz, target_xyz):
    if len(source_xyz) == 0 or len(target_xyz) == 0:
        print(name, "EMPTY")
        return
    tree = cKDTree(target_xyz)
    d, _ = tree.query(source_xyz, k=1)
    print(
        f"{name:28s} "
        f"median={np.median(d):.5f}m "
        f"p90={np.percentile(d,90):.5f}m "
        f"within_10cm={(d < 0.10).mean()*100:.1f}% "
        f"within_50cm={(d < 0.50).mean()*100:.1f}%"
    )

print("=" * 75)
print("1. PREVIOUS-SCAN ALIGNMENT CHECK")
print("=" * 75)

# Current five-frame file 00545 contains scan 00544 as time=-1.
old = points(SINGLE / "training/velodyne/00544.bin")
combined = points(ROOT / "training/velodyne/00545.bin")
previous = combined[combined[:, 6] == -1]

print("Standalone 00544:", old.shape)
print("00545 time=-1:", previous.shape)
print("Current 00545 scan:", (combined[:, 6] == 0).sum())

compare("Raw XYZ", previous[:, :3], old[:, :3])

T_old = pose("00544")
T_new = pose("00545")

# Test both possible transform directions. The correct direction
# depends on the documented convention of odomToCamera.
T_old_to_new_A = T_new @ np.linalg.inv(T_old)
T_old_to_new_B = np.linalg.inv(T_new) @ T_old

def transform_xyz(xyz, T):
    homogeneous = np.column_stack([xyz, np.ones(len(xyz))])
    return (T @ homogeneous.T).T[:, :3]

compare(
    "Pose: Tnew @ inv(Told)",
    transform_xyz(old[:, :3], T_old_to_new_A),
    previous[:, :3],
)
compare(
    "Pose: inv(Tnew) @ Told",
    transform_xyz(old[:, :3], T_old_to_new_B),
    previous[:, :3],
)

print("\nPose translation delta:")
print(np.round(T_new[:3, 3] - T_old[:3, 3], 6))
print("Relative transform A:")
print(np.round(T_old_to_new_A, 6))

print("\n" + "=" * 75)
print("2. TEMPORAL WINDOW SPLIT-LEAKAGE CHECK")
print("=" * 75)

split_ids = {}
for split in ["train", "val", "test"]:
    ids = (ROOT / "ImageSets" / f"{split}.txt").read_text().split()
    split_ids[split] = set(ids)
    print(f"{split}: {len(ids)} IDs")

# A five-scan window ending at frame N can share raw scans with
# a window ending at N-1 ... N-4, provided those IDs are consecutive.
owners = {}
for split, ids in split_ids.items():
    for fid in ids:
        if fid.isdigit():
            owners[int(fid)] = split

cross_split_pairs = []
for frame, split in owners.items():
    for earlier in range(frame - 4, frame):
        other = owners.get(earlier)
        if other is not None and other != split:
            cross_split_pairs.append((earlier, other, frame, split))

print("Cross-split frame pairs within 4 IDs:", len(cross_split_pairs))
for row in cross_split_pairs[:30]:
    print("earlier frame/split -> later frame/split:", row)

# Count split boundaries where consecutive numeric IDs have different owners.
boundaries = []
ordered = sorted(owners.items())
for (a, sa), (b, sb) in zip(ordered, ordered[1:]):
    if b - a <= 4 and sa != sb:
        boundaries.append((a, sa, b, sb))

print("Nearby split boundaries:", len(boundaries))
for row in boundaries[:30]:
    print(row)

print("\n" + "=" * 75)
print("3. SUMMARY")
print("=" * 75)
print("Alignment comparison and split-overlap checks complete.")
