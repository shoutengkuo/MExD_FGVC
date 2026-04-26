import argparse
import csv
import os
from typing import Dict, Tuple


def _read_key_value_txt(path: str) -> Dict[int, str]:
    table: Dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, value = line.split(" ", 1)
            table[int(key)] = value
    return table


def _read_split_txt(path: str) -> Dict[int, int]:
    table: Dict[int, int] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            image_id, is_train = line.split()
            table[int(image_id)] = int(is_train)
    return table


def _read_labels_txt(path: str) -> Dict[int, int]:
    table: Dict[int, int] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            image_id, class_id = line.split()
            table[int(image_id)] = int(class_id) - 1  # convert to 0-based
    return table


def _build_feature_rel_path(image_rel_path: str, ext: str) -> str:
    stem, _ = os.path.splitext(image_rel_path)
    return os.path.join("data", "CUB_200_2011", "offline_features", f"{stem}{ext}")


def build_csvs(cub_root: str, train_csv: str, val_csv: str, feature_ext: str) -> Tuple[int, int]:
    images_txt = os.path.join(cub_root, "images.txt")
    split_txt = os.path.join(cub_root, "train_test_split.txt")
    labels_txt = os.path.join(cub_root, "image_class_labels.txt")

    id_to_image = _read_key_value_txt(images_txt)
    id_to_split = _read_split_txt(split_txt)
    id_to_label = _read_labels_txt(labels_txt)

    image_ids = sorted(id_to_image.keys())

    train_rows = []
    val_rows = []

    for image_id in image_ids:
        if image_id not in id_to_split or image_id not in id_to_label:
            continue
        rel_img = id_to_image[image_id]
        label = id_to_label[image_id]
        feature_path = _build_feature_rel_path(rel_img, feature_ext)
        row = {"feature_path": feature_path.replace("\\", "/"), "label": label}

        if id_to_split[image_id] == 1:
            train_rows.append(row)
        else:
            val_rows.append(row)

    for out_path, rows in ((train_csv, train_rows), (val_csv, val_rows)):
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["feature_path", "label"])
            writer.writeheader()
            writer.writerows(rows)

    return len(train_rows), len(val_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build train/val CSV from official CUB-200 split files."
    )
    parser.add_argument(
        "--cub_root",
        type=str,
        default="data/CUB_200_2011",
        help="Directory containing images.txt, train_test_split.txt, image_class_labels.txt",
    )
    parser.add_argument("--train_csv", type=str, default="train.csv")
    parser.add_argument("--val_csv", type=str, default="val.csv")
    parser.add_argument(
        "--feature_ext",
        type=str,
        default=".pt",
        choices=[".pt", ".npy"],
        help="Offline feature file extension used in generated feature_path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_n, val_n = build_csvs(args.cub_root, args.train_csv, args.val_csv, args.feature_ext)
    print(f"Generated {args.train_csv}: {train_n} rows")
    print(f"Generated {args.val_csv}: {val_n} rows")


if __name__ == "__main__":
    main()
