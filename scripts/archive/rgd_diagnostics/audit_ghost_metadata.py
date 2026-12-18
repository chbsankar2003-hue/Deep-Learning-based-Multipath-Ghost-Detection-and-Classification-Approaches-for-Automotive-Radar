from collections import Counter
import random

import h5py
import numpy as np

from src.datasets.radar_ghost_dataset import RadarGhostDataset

random.seed(42)
np.random.seed(42)

def strings(values):
    return [str(v).strip() for v in values]

print("\n========== RADIAL VELOCITY DISTRIBUTION ==========")

for split, count in [("train", 300), ("val", 200), ("test", 200)]:
    ds = RadarGhostDataset(split=split)
    indices = random.sample(range(len(ds)), min(count, len(ds)))

    velocities = []
    by_class = {0: [], 1: [], 2: []}
    labels_count = Counter()

    for idx in indices:
        s = ds[idx]
        x = s["features"].numpy()
        y = s["labels"]["target_label"].numpy()

        velocities.extend(x[:, 2].tolist())
        labels_count.update(y.tolist())

        for cls in by_class:
            by_class[cls].extend(x[y == cls, 2].tolist())

    v = np.asarray(velocities)
    print(f"\n{split}: {len(indices)} frames, {len(v)} points")
    print("Labels:", dict(labels_count))
    print("All velocity quantiles:")
    print(dict(zip(
        ["min", "1%", "5%", "10%", "25%", "50%", "75%", "90%", "95%", "99%", "max"],
        np.round(np.percentile(v, [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]), 3)
    )))
    for threshold in [0.5, 1.0, 2.0, 5.0]:
        print(f"Fraction |vr| < {threshold}: {np.mean(np.abs(v) < threshold):.4f}")

    for cls, values in by_class.items():
        a = np.asarray(values)
        if len(a):
            print(
                f"class {cls}: n={len(a)}, "
                f"median_vr={np.median(a):.3f}, "
                f"fraction_abs_vr_lt_0.5={np.mean(np.abs(a) < 0.5):.4f}"
            )

print("\n========== GHOST-POINT METADATA ==========")

ds = RadarGhostDataset(split="train")
found = 0
all_ghost_mirrors = Counter()
all_ghost_sensors = Counter()
all_ghost_labels = Counter()

for idx in range(len(ds)):
    s = ds[idx]
    y = s["labels"]["target_label"].numpy()
    gm = y == 2

    if not gm.any():
        continue

    found += 1
    x = s["features"].numpy()
    ids = s["instance_ids"].numpy()
    mirrors = strings(s["mirror"])
    sensors = strings(s["sensor"])
    human = strings(s["human_readable_label"])
    uuids = strings(s["uuid"])

    all_ghost_mirrors.update(mirrors[i] for i in np.flatnonzero(gm))
    all_ghost_sensors.update(sensors[i] for i in np.flatnonzero(gm))
    all_ghost_labels.update(human[i] for i in np.flatnonzero(gm))

    if found <= 15:
        print(f"\nSequence={s['sequence']} frame={s['frame_id']}")
        for i in np.flatnonzero(gm):
            print({
                "ghost_index": int(i),
                "xy": np.round(x[i, :2], 3).tolist(),
                "vr": round(float(x[i, 2]), 3),
                "amplitude": round(float(x[i, 3]), 3),
                "instance_id": int(ids[i]),
                "sensor": sensors[i],
                "mirror": mirrors[i],
                "human_label": human[i],
                "uuid": uuids[i],
            })

            # Show the five nearest real-labelled points in this frame.
            real_indices = np.flatnonzero(y == 1)
            if len(real_indices):
                distances = np.linalg.norm(
                    x[real_indices, :2] - x[i, :2], axis=1
                )
                nearest = real_indices[np.argsort(distances)[:5]]
                print("  nearest real points:")
                for j in nearest:
                    print({
                        "distance_m": round(float(np.linalg.norm(x[j, :2] - x[i, :2])), 3),
                        "xy": np.round(x[j, :2], 3).tolist(),
                        "vr": round(float(x[j, 2]), 3),
                        "instance_id": int(ids[j]),
                        "sensor": sensors[j],
                        "mirror": mirrors[j],
                        "human_label": human[j],
                    })

    if found >= 100:
        break

print("\nGhost-containing frames inspected:", found)
print("Ghost mirror values:", all_ghost_mirrors.most_common(30))
print("Ghost sensor values:", all_ghost_sensors.most_common(20))
print("Ghost human labels:", all_ghost_labels.most_common(20))

print("\n========== RAW HDF5 SCHEMA ==========")

ds = RadarGhostDataset(split="train")
file_path, frame_id, indices = ds.samples[0]

with h5py.File(file_path, "r") as f:
    print("File:", file_path)
    print("Top-level keys:", list(f.keys()))
    radar = f["radar"]
    print("Radar dtype fields:", radar.dtype.names)
    print("Radar shape:", radar.shape)

    for name in radar.dtype.names:
        field = radar.dtype.fields[name][0]
        print(f"{name}: dtype={field}, shape={getattr(field, 'shape', None)}")

    print("\nAttributes:")
    for key, value in radar.attrs.items():
        print(key, "=", value)

print("\n========== AUDIT COMPLETE ==========")
