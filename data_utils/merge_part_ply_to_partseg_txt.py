"""
Merge per-part .ply files into PointNet/PointNet++ part-segmentation .txt samples.

Expected input layout for a single object category:

input_root/
├─ object_0001/
│  ├─ part_01.ply
│  ├─ part_02.ply
│  └─ ...
├─ object_0002/
│  ├─ part_01.ply
│  ├─ part_02.ply
│  └─ ...
└─ ...

The script writes a ShapeNet-like dataset:

output_root/
├─ synsetoffset2category.txt
├─ train_test_split/
│  ├─ shuffled_train_file_list.json
│  ├─ shuffled_val_file_list.json
│  └─ shuffled_test_file_list.json
└─ <category_dir>/
   ├─ object_0001.txt
   ├─ object_0002.txt
   └─ ...

Each output .txt line is:
  x y z part_label
or
  x y z nx ny nz part_label
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from visualizer.plyfile import PlyData


def numeric_aware_key(value):
    text = str(value)
    stem = Path(text).stem
    parts = re.split(r"(\d+)", stem)
    key = []
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            key.append((0, int(part)))
        else:
            key.append((1, part.lower()))
    return key


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert per-part .ply files into PointNet part-segmentation .txt samples."
    )
    parser.add_argument(
        "--input_root",
        required=True,
        help="Directory containing one subdirectory per object instance.",
    )
    parser.add_argument(
        "--output_root",
        required=True,
        help="Dataset root to write, e.g. data/my_single_object_partseg.",
    )
    parser.add_argument(
        "--category_name",
        default="MyObject",
        help="Category name written to synsetoffset2category.txt.",
    )
    parser.add_argument(
        "--category_dir",
        default="myobject",
        help="Subdirectory under output_root where merged .txt files are stored.",
    )
    parser.add_argument(
        "--part_label_mode",
        choices=["filename", "order"],
        default="filename",
        help=(
            "How to map parts to labels. 'filename' uses the sorted part file stem as the global key. "
            "'order' assigns labels 0..N-1 by sorted filename order within each object."
        ),
    )
    parser.add_argument(
        "--part_map_json",
        default=None,
        help=(
            "Optional JSON file mapping part file stem to integer label, "
            'e.g. {"part_01": 0, "part_02": 1}. Overrides automatic label assignment.'
        ),
    )
    parser.add_argument(
        "--expected_num_parts",
        type=int,
        default=None,
        help="Optional consistency check for number of .ply parts per object, e.g. 36.",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="Train split ratio.",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.15,
        help="Validation split ratio.",
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.15,
        help="Test split ratio.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for split generation.",
    )
    parser.add_argument(
        "--include_normals",
        action="store_true",
        help="Require normals and write x y z nx ny nz part_label.",
    )
    parser.add_argument(
        "--object_glob",
        default="*",
        help="Glob pattern to select object instance directories under input_root.",
    )
    return parser.parse_args()


def read_ply_vertices(ply_path):
    ply_data = PlyData.read(str(ply_path))
    vertex = ply_data["vertex"].data
    names = vertex.dtype.names or ()

    required_xyz = ("x", "y", "z")
    if not all(name in names for name in required_xyz):
        raise ValueError(f"{ply_path} does not contain x/y/z vertex properties.")

    xyz = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float32)

    has_normals = all(name in names for name in ("nx", "ny", "nz"))
    normals = None
    if has_normals:
        normals = np.column_stack([vertex["nx"], vertex["ny"], vertex["nz"]]).astype(np.float32)

    return xyz, normals


def load_part_map(part_map_json):
    if part_map_json is None:
        return None

    with open(part_map_json, "r", encoding="utf-8") as f:
        raw_map = json.load(f)

    normalized = {}
    for key, value in raw_map.items():
        normalized[str(key)] = int(value)
    return normalized


def discover_object_dirs(input_root, object_glob):
    object_dirs = sorted(
        (path for path in input_root.glob(object_glob) if path.is_dir()),
        key=lambda path: numeric_aware_key(path.name),
    )
    if not object_dirs:
        raise ValueError(f"No object directories found in {input_root} with glob '{object_glob}'.")
    return object_dirs


def collect_part_files(object_dir):
    part_files = sorted(object_dir.glob("*.ply"), key=lambda path: numeric_aware_key(path.name))
    if not part_files:
        raise ValueError(f"No .ply files found in object directory: {object_dir}")
    return part_files


def build_filename_label_map(object_dirs):
    part_names = set()
    for object_dir in object_dirs:
        for part_file in collect_part_files(object_dir):
            part_names.add(part_file.stem)

    sorted_names = sorted(part_names, key=numeric_aware_key)
    return {name: idx for idx, name in enumerate(sorted_names)}


def validate_split_ratios(train_ratio, val_ratio, test_ratio):
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(
            f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total:.6f}"
        )


def assign_part_label(part_file, local_index, args, filename_label_map):
    if filename_label_map is not None:
        return filename_label_map[part_file.stem]
    if args.part_label_mode == "filename":
        raise ValueError("filename label mode requires a filename label map.")
    return local_index


def merge_one_object(object_dir, output_txt_path, args, filename_label_map):
    part_files = collect_part_files(object_dir)
    if args.expected_num_parts is not None and len(part_files) != args.expected_num_parts:
        raise ValueError(
            f"{object_dir} has {len(part_files)} parts, expected {args.expected_num_parts}."
        )

    merged_rows = []
    for local_index, part_file in enumerate(part_files):
        xyz, normals = read_ply_vertices(part_file)
        if args.include_normals and normals is None:
            raise ValueError(
                f"{part_file} is missing nx/ny/nz, but --include_normals was requested."
            )

        part_label = assign_part_label(part_file, local_index, args, filename_label_map)
        part_column = np.full((xyz.shape[0], 1), part_label, dtype=np.int32)

        if args.include_normals:
            rows = np.hstack([xyz, normals, part_column.astype(np.float32)])
        else:
            rows = np.hstack([xyz, part_column.astype(np.float32)])
        merged_rows.append(rows)

    merged = np.vstack(merged_rows)
    np.savetxt(output_txt_path, merged, fmt="%.6f")


def build_split_entries(stems, category_dir):
    return [f"shape_data/{category_dir}/{stem}" for stem in stems]


def write_splits(stems, output_root, category_dir, train_ratio, val_ratio, seed):
    stems = list(stems)
    random.Random(seed).shuffle(stems)

    num_total = len(stems)
    num_train = int(num_total * train_ratio)
    num_val = int(num_total * val_ratio)
    num_test = num_total - num_train - num_val

    if num_total < 3:
        raise ValueError("At least 3 object samples are recommended so train/val/test can all be non-empty.")
    if num_train == 0 or num_val == 0 or num_test == 0:
        raise ValueError(
            "Current split ratios produce an empty split. Add more samples or adjust ratios."
        )

    train_stems = stems[:num_train]
    val_stems = stems[num_train:num_train + num_val]
    test_stems = stems[num_train + num_val:]

    split_dir = output_root / "train_test_split"
    split_dir.mkdir(parents=True, exist_ok=True)

    split_payloads = {
        "shuffled_train_file_list.json": build_split_entries(train_stems, category_dir),
        "shuffled_val_file_list.json": build_split_entries(val_stems, category_dir),
        "shuffled_test_file_list.json": build_split_entries(test_stems, category_dir),
    }

    for filename, payload in split_payloads.items():
        with open(split_dir / filename, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


def write_category_file(output_root, category_name, category_dir):
    with open(output_root / "synsetoffset2category.txt", "w", encoding="utf-8") as f:
        f.write(f"{category_name} {category_dir}\n")


def write_metadata_summary(output_root, category_name, category_dir, label_map, include_normals):
    summary = {
        "category_name": category_name,
        "category_dir": category_dir,
        "num_parts": len(set(label_map.values())),
        "include_normals": include_normals,
        "part_label_map": dict(
            sorted(label_map.items(), key=lambda item: (item[1], numeric_aware_key(item[0])))
        ),
    }
    with open(output_root / "part_label_map.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    args = parse_args()
    validate_split_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    category_output_dir = output_root / args.category_dir

    object_dirs = discover_object_dirs(input_root, args.object_glob)
    explicit_label_map = load_part_map(args.part_map_json)

    if explicit_label_map is not None:
        filename_label_map = explicit_label_map
    elif args.part_label_mode == "filename":
        filename_label_map = build_filename_label_map(object_dirs)
    else:
        filename_label_map = None

    output_root.mkdir(parents=True, exist_ok=True)
    category_output_dir.mkdir(parents=True, exist_ok=True)

    written_stems = []
    for object_dir in object_dirs:
        output_txt_path = category_output_dir / f"{object_dir.name}.txt"
        merge_one_object(object_dir, output_txt_path, args, filename_label_map)
        written_stems.append(object_dir.name)

    if filename_label_map is None:
        num_parts = args.expected_num_parts
        if num_parts is None:
            num_parts = len(collect_part_files(object_dirs[0]))
        filename_label_map = {f"sorted_index_{idx:02d}": idx for idx in range(num_parts)}

    write_category_file(output_root, args.category_name, args.category_dir)
    write_splits(
        stems=written_stems,
        output_root=output_root,
        category_dir=args.category_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    write_metadata_summary(
        output_root=output_root,
        category_name=args.category_name,
        category_dir=args.category_dir,
        label_map=filename_label_map,
        include_normals=args.include_normals,
    )

    print(f"Converted {len(written_stems)} object instances.")
    print(f"Output dataset root: {output_root}")
    print(f"Merged txt samples: {category_output_dir}")
    print(f"Category file: {output_root / 'synsetoffset2category.txt'}")
    print(f"Split files: {output_root / 'train_test_split'}")
    print(f"Part label map: {output_root / 'part_label_map.json'}")


if __name__ == "__main__":
    main()
