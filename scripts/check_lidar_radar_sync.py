from pathlib import Path
import h5py
import numpy as np

ROOT = Path.home() / "Datasets" / "RadarGhostDataset"
FILE = ROOT / "original/train/scenario-01_sequence-01_cycl_train.h5"

with h5py.File(FILE, "r") as f:
    lidar = f["lidar"][:]
    radar = f["radar"][:]

print("\n========== DATASET COUNTS ==========")
print("LiDAR points:", len(lidar))
print("Radar points:", len(radar))

lt, lc = np.unique(lidar["timestamp"], return_counts=True)
rt = np.unique(radar["frame_timestamp"])
frames = np.unique(radar["frame"])

print("\n========== LIDAR TIMESTAMPS ==========")
print("Unique LiDAR timestamps:", len(lt))
print("First 20:", lt[:20])
print("Last 20:", lt[-20:])
print("Timestamp range:", int(lt.min()), "to", int(lt.max()))
print("Points per timestamp: min", int(lc.min()),
      "median", float(np.median(lc)), "max", int(lc.max()))

print("\n========== RADAR FRAME TIMESTAMPS ==========")
print("Radar frames:", len(frames))
print("Unique radar frame timestamps:", len(rt))
print("First 20:", rt[:20])
print("Last 20:", rt[-20:])
print("Timestamp range:", int(rt.min()), "to", int(rt.max()))

print("\n========== NEAREST LIDAR TIMESTAMP FOR RADAR FRAMES 59–63 ==========")

for frame in range(59, 64):
    rows = radar[radar["frame"] == frame]
    if len(rows) == 0:
        print(f"Frame {frame}: no radar records")
        continue

    radar_ts = int(np.median(rows["frame_timestamp"]))
    idx = np.searchsorted(lt, radar_ts)

    candidates = []
    if idx < len(lt):
        candidates.append(idx)
    if idx > 0:
        candidates.append(idx - 1)

    best = min(candidates, key=lambda i: abs(int(lt[i]) - radar_ts))
    lidar_ts = int(lt[best])

    print(
        f"\nFrame {frame}: radar timestamp={radar_ts}"
        f"\n  nearest LiDAR timestamp={lidar_ts}"
        f"\n  absolute difference={abs(lidar_ts-radar_ts)}"
        f"\n  LiDAR points at that timestamp={int(lc[best])}"
    )

print("\n========== FIRST 20 LIDAR SCAN SUMMARIES ==========")
for timestamp, count in zip(lt[:20], lc[:20]):
    pts = lidar[lidar["timestamp"] == timestamp]
    xy = np.column_stack((pts["x_cc"], pts["y_cc"]))
    print(
        f"timestamp={int(timestamp):10d}  points={int(count):5d}  "
        f"x=[{xy[:,0].min():7.2f},{xy[:,0].max():7.2f}]  "
        f"y=[{xy[:,1].min():7.2f},{xy[:,1].max():7.2f}]"
    )

print("\n========== CHECK COMPLETE ==========")
