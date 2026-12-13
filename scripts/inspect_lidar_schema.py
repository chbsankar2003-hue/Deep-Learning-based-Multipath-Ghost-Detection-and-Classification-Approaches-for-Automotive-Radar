from pathlib import Path
import h5py
import numpy as np

ROOT = Path.home() / "Datasets" / "RadarGhostDataset"
FILENAME = "scenario-01_sequence-01_cycl_train.h5"

print("\n========== LOCATING HDF5 FILE ==========")

matches = list(ROOT.rglob(FILENAME))

if not matches:
    raise FileNotFoundError(
        f"Could not find {FILENAME} under {ROOT}"
    )

path = matches[0]
print("File:", path)
print("Size:", round(path.stat().st_size / (1024**2), 2), "MB")


def describe_object(name, obj):
    print(f"\n--- {name} ---")
    print("Type:", type(obj).__name__)

    if isinstance(obj, h5py.Dataset):
        print("Shape:", obj.shape)
        print("Dtype:", obj.dtype)
        if obj.dtype.names:
            print("Fields:", obj.dtype.names)

    print("Attributes:")
    for key, value in obj.attrs.items():
        print(f"  {key}: {value}")


def print_records(dataset, frame_range=(37, 41), max_records=12):
    print("\nDataset:", dataset.name)
    print("Shape:", dataset.shape)
    print("Dtype:", dataset.dtype)

    if dataset.dtype.names:
        names = dataset.dtype.names
        print("Fields:", names)

        if "frame" in names:
            frames = dataset["frame"]
            mask = (
                (frames >= frame_range[0])
                & (frames <= frame_range[1])
            )
            indices = np.flatnonzero(mask)

            print(
                f"Records in frames {frame_range[0]}–{frame_range[1]}:",
                len(indices)
            )

            for i in indices[:max_records]:
                print(dataset[int(i)])

            if len(indices) > max_records:
                print("... additional matching records omitted")

        else:
            print("First records:")
            for i in range(min(max_records, len(dataset))):
                print(dataset[i])

    else:
        print("First values:")
        print(dataset[:min(max_records, len(dataset))])


print("\n========== HDF5 STRUCTURE ==========")

with h5py.File(path, "r") as f:

    print("Top-level keys:", list(f.keys()))
    print("File attributes:")
    for key, value in f.attrs.items():
        print(f"  {key}: {value}")

    print("\n========== RECURSIVE OBJECT INSPECTION ==========")

    def visitor(name, obj):
        describe_object(name, obj)

    f.visititems(visitor)

    print("\n========== LIDAR DATA ==========")

    if "lidar" not in f:
        print("No top-level lidar object found.")

    elif isinstance(f["lidar"], h5py.Dataset):
        print_records(f["lidar"])

    else:
        print("LiDAR is a group.")
        print("LiDAR children:", list(f["lidar"].keys()))

        def inspect_lidar(name, obj):
            if isinstance(obj, h5py.Dataset):
                print_records(obj)

        f["lidar"].visititems(inspect_lidar)

    print("\n========== RADAR DATA: FRAMES 37–41 ==========")

    if "radar" in f and isinstance(f["radar"], h5py.Dataset):
        print_records(
            f["radar"],
            frame_range=(37, 41),
            max_records=15
        )

    print("\n========== RADAR FIELD SUMMARY ==========")

    if "radar" in f and f["radar"].dtype.names:
        radar = f["radar"]
        names = radar.dtype.names

        for field in names:
            values = radar[field]

            if values.dtype.kind in "SUO":
                unique = []
                for value in values[:]:
                    if isinstance(value, bytes):
                        value = value.decode(
                            "utf-8", errors="replace"
                        )
                    value = str(value).strip()
                    if value and value not in unique:
                        unique.append(value)
                    if len(unique) >= 30:
                        break

                print(field, "examples:", unique)

            elif values.dtype.kind in "iuf":
                arr = np.asarray(values[:])
                print(
                    field,
                    "min:", np.nanmin(arr),
                    "max:", np.nanmax(arr),
                    "unique sample:", np.unique(arr[:1000])[:15]
                )

print("\n========== INSPECTION COMPLETE ==========")
