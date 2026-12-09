
import argparse
from pathlib import Path
import h5py

def inspect_file(path):
    lines = [f"\n========== FILE: {path.name} =========="]

    with h5py.File(path, "r") as h5:
        lines.append(f"Top-level keys: {list(h5.keys())}")

        for key, value in h5.attrs.items():
            lines.append(f"[FILE ATTRIBUTE] {key}: {str(value)[:200]}")

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                lines.append(
                    f"[DATASET] {name} | "
                    f"shape={obj.shape} | dtype={obj.dtype} | "
                    f"size={obj.size}"
                )

                # Read example values only for small datasets.
                if obj.size <= 20:
                    lines.append(f"    example values: {obj[()]}")
            else:
                lines.append(f"[GROUP] {name}")

            for key, value in obj.attrs.items():
                lines.append(f"    ATTRIBUTE {key}: {str(value)[:200]}")

        h5.visititems(visit)

    return lines

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--file", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.file:
        files = [args.file]
    elif args.root:
        files = []
        for split in ["train", "val", "test"]:
            split_files = sorted((args.root / split).glob("*.h5"))
            print(f"{split}: {len(split_files)} HDF5 files")
            if split_files:
                files.append(split_files[0])
    else:
        parser.error("Provide --root or --file")

    lines = []
    for path in files:
        if path.exists():
            lines.extend(inspect_file(path))
        else:
            print("File not found:", path)

    report = "\n".join(lines)
    print(report)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print("\nSaved:", args.out)

if __name__ == "__main__":
    main()
