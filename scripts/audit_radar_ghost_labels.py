from pathlib import Path
from collections import Counter, defaultdict

import h5py
import numpy as np

ROOT = Path.home() / "Datasets/RadarGhostDataset/original"
SPLITS = ["train", "val", "test"]

label_counts = defaultdict(Counter)
id_label_pairs = defaultdict(Counter)
mirror_counts = defaultdict(Counter)
feature_values = defaultdict(lambda: defaultdict(list))

for split in SPLITS:
    folder = ROOT / split
    files = sorted(folder.glob("*.h5"))

    print(f"\nAuditing {split}: {len(files)} sequences")

    for file_path in files:
        with h5py.File(file_path, "r") as f:
            radar = f["radar"]

            labels = radar["human_readable_label"][:]
            ids = radar["label_id"][:]
            mirrors = radar["mirror"][:]

            for raw_id, raw_label, raw_mirror in zip(ids, labels, mirrors):
                label = raw_label.decode("utf-8", errors="replace").strip()
                mirror = raw_mirror.decode("utf-8", errors="replace").strip()

                label_counts[split][label] += 1
                id_label_pairs[split][(int(raw_id), label)] += 1
                mirror_counts[split][mirror or "<empty>"] += 1

            for field in ["x_cc", "y_cc", "vr_sc", "amp"]:
                values = np.asarray(radar[field][:], dtype=np.float64)
                values = values[np.isfinite(values)]
                feature_values[split][field].append(values)

    print(f"  Files: {len(files)}")
    print(f"  Radar records: {sum(label_counts[split].values()):,}")

output = []

for split in SPLITS:
    output.append(f"\n{'=' * 80}\n{split.upper()} LABEL COUNTS\n{'=' * 80}")

    for label, count in label_counts[split].most_common():
        output.append(f"{count:12,} | {label}")

    output.append(f"\n{split.upper()} NUMERIC ID / TEXT LABEL PAIRS")
    for (raw_id, label), count in sorted(id_label_pairs[split].items()):
        output.append(f"{raw_id:7d} | {count:12,} | {label}")

    output.append(f"\n{split.upper()} MIRROR FIELD COUNTS")
    for mirror, count in mirror_counts[split].most_common():
        output.append(f"{count:12,} | {mirror}")

    output.append(f"\n{split.upper()} FEATURE STATISTICS")
    for field in ["x_cc", "y_cc", "vr_sc", "amp"]:
        values = np.concatenate(feature_values[split][field])
        q = np.percentile(values, [0, 1, 25, 50, 75, 99, 100])
        output.append(
            f"{field:8s} min={q[0]:.5g}, p01={q[1]:.5g}, "
            f"p25={q[2]:.5g}, median={q[3]:.5g}, "
            f"p75={q[4]:.5g}, p99={q[5]:.5g}, max={q[6]:.5g}"
        )

report = "\n".join(output)
report_path = Path("docs/radar_ghost_label_feature_audit.txt")
report_path.write_text(report)

print("\n".join(output))
print(f"\nFull report saved to: {report_path}")
