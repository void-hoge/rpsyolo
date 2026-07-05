import csv
import random
import shutil
import subprocess
import tomllib
import yaml
from tqdm import tqdm
from pathlib import Path


def download_kaggle_dataset(dataset: str, download_dir: Path):
    download_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset,
        "-p",
        str(download_dir),
        "--unzip",
    ]
    subprocess.run(command, check=True)

def read_annotations(filename: Path):
    with open(filename) as f:
        annotations = [
            {key: value.strip() for key, value in row.items()}
            for row in csv.DictReader(f)
        ]
    return {
        row["filename"]: row for row in annotations
    }

def convert_to_yolo_label(row, class_to_id):
    # Fetch contents
    filename = row["filename"]
    image_width = float(row["width"])
    image_height = float(row["height"])
    xmin = float(row["xmin"])
    xmax = float(row["xmax"])
    ymin = float(row["ymin"])
    ymax = float(row["ymax"])

    # Convert to the yolo format
    x_center = ((xmin + xmax) / 2.0) / image_width
    y_center = ((ymin + ymax) / 2.0) / image_height
    width = (xmax - xmin) / image_width
    height = (ymax - ymin) / image_height
    class_id = class_to_id[row["class"].lower()]

    return (
        f"{class_id} "
        f"{x_center:.6f} "
        f"{y_center:.6f} "
        f"{width:.6f} "
        f"{height:.6f} "
    )


def save_yolo_dataset(src_dir: Path, src_files: list[Path], annotations, dst_dir: Path, split: str, class_to_id):
    dst_images_dir = dst_dir / "images" / split
    dst_labels_dir = dst_dir / "labels" / split
    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_labels_dir.mkdir(parents=True, exist_ok=True)

    for filename in tqdm(src_files, desc=f"Converting {split} dataset"):
        if not (src_dir / filename).exists():
            raise FileNotFoundError(f"Image not found: { src_dir / filename}")
        shutil.copy2(
            src_dir / filename,
            dst_images_dir / filename,
        )
        if filename in annotations:
            line = convert_to_yolo_label(annotations[filename], class_to_id)
        else:
            line = ""
        (dst_labels_dir / f"{Path(filename).stem}.txt").write_text(line)


def convert_to_yolo_format(src_dir: Path, dst_dir: Path, classes):
    src_train_dir = src_dir / "train/train"
    src_test_dir = src_dir / "test/test"
    src_train_annotations_file = src_train_dir / "_annotations.csv"
    src_test_annotations_file = src_test_dir / "_annotations.csv"

    src_train_annotations = read_annotations(src_train_annotations_file)
    src_test_annotations = read_annotations(src_test_annotations_file)

    def get_images(directory: Path):
        return sorted(
            path.name for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in [".jpg", ".jpeg", ".png"]
        )
    src_train_images = get_images(src_train_dir)
    src_test_images = get_images(src_test_dir)

    random.shuffle(src_train_images)
    val_starts = int(len(src_train_images) * 0.8)
    src_val_images = src_train_images[val_starts:]
    src_train_images = src_train_images[:val_starts]

    save_yolo_dataset(
        src_train_dir,
        src_train_images,
        src_train_annotations,
        dst_dir,
        "train",
        {cls: i for i, cls in enumerate(classes)}
    )
    save_yolo_dataset(
        src_train_dir,
        src_val_images,
        src_train_annotations,
        dst_dir,
        "val",
        {cls: i for i, cls in enumerate(classes)}
    )
    save_yolo_dataset(
        src_test_dir,
        src_test_images,
        src_test_annotations,
        dst_dir,
        "test",
        {cls: i for i, cls in enumerate(classes)}
    )
    dataset = {
        "path": str(dst_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": classes
    }
    yaml_path = dst_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset, sort_keys=False))


def main():
    random.seed(0)
    with open("configs.toml", "rb") as f:
        configs = tomllib.load(f)
    dataset_configs = configs["dataset"]
    download_kaggle_dataset(
        dataset_configs["dataset"],
        Path(dataset_configs["download_dir"]))
    convert_to_yolo_format(
        Path(dataset_configs["download_dir"]),
        Path(dataset_configs["dataset_dir"]),
        dataset_configs["classes"])


if __name__ == "__main__":
    main()
