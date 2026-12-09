from pathlib import Path
from collections import Counter, defaultdict

import h5py
import numpy as np


ROOT = Path.home() / "Datasets/RadarGhostDataset/original"
SPLITS = ["train", "val", "test"]


def decode(value):

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()

    return str(value).strip()


for split in SPLITS:

    print("\n" + "=" * 75)
    print("SPLIT:", split)
    print("=" * 75)

    id_counts = Counter()
    label_by_instance = defaultdict(Counter)

    target_records = 0
    background_records = 0
    ignored_records = 0

    files = sorted((ROOT / split).glob("*.h5"))

    for path in files:

        with h5py.File(path, "r") as f:

            radar = f["radar"]

            raw_ids = radar["instance_id"][:]
            raw_labels = radar["label_id"][:]
            text_labels = radar["human_readable_label"][:]

            for instance_id, raw_label, text_label in zip(
                raw_ids,
                raw_labels,
                text_labels
            ):

                instance_id = int(instance_id)
                raw_label = int(raw_label)
                label = decode(text_label).lower()

                id_counts[instance_id] += 1

                if (
                    raw_label in (-1, -2)
                    or "sketchy" in label
                    or raw_label < -2
                ):
                    ignored_records += 1
                    continue

                if raw_label == 0 or label == "background":
                    background_records += 1
                    continue

                if (
                    "real-object" in label
                    or "multi-path-reflection" in label
                    or "bounce" in label
                ):
                    target_records += 1
                    label_by_instance[instance_id][label] += 1
                else:
                    ignored_records += 1

    print("Sequences:", len(files))
    print("Target records:", f"{target_records:,}")
    print("Background records:", f"{background_records:,}")
    print("Ignored records:", f"{ignored_records:,}")

    print("\nINSTANCE ID FREQUENCIES")
    for value, count in id_counts.most_common(15):
        print(f"{value:12d} : {count:,}")

    print("\nINSTANCE ID SUMMARY")
    print("Unique IDs:", len(id_counts))
    print("ID zero records:", id_counts.get(0, 0))
    print("Negative ID records:", sum(
        count for value, count in id_counts.items() if value < 0
    ))
    print("Positive ID records:", sum(
        count for value, count in id_counts.items() if value > 0
    ))

    print("\nEXAMPLE INSTANCE-TO-LABEL MAPPINGS")

    shown = 0

    for instance_id, counts in label_by_instance.items():

        if instance_id <= 0:
            continue

        print(
            "Instance:",
            instance_id,
            "| Labels:",
            dict(counts)
        )

        shown += 1

        if shown >= 15:
            break

    mixed = sum(
        1 for instance_id, counts in label_by_instance.items()
        if instance_id > 0 and len(counts) > 1
    )

    print("\nPositive instance IDs associated with multiple label texts:", mixed)

print("\nINSTANCE/AFFINITY AUDIT COMPLETED.")
