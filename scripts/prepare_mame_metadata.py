from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare train/val/test CSVs and class names from the official MAMe metadata."
    )
    parser.add_argument(
        "--metadata-dir",
        default=str(Path(__file__).resolve().parents[1] / "data" / "mame_metadata"),
        help="Directory containing MAMe_dataset.csv and MAMe_labels.csv",
    )
    parser.add_argument(
        "--image-root",
        default=str(Path(__file__).resolve().parents[1] / "data" / "data_256"),
        help="Directory containing the extracted 256x256 image files",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parents[1] / "data" / "splits"),
        help="Directory where split CSVs and class_names.txt will be written",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_dir = Path(args.metadata_dir)
    image_root = Path(args.image_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = metadata_dir / "MAMe_dataset.csv"
    labels_path = metadata_dir / "MAMe_labels.csv"

    dataset = pd.read_csv(dataset_path)
    labels = pd.read_csv(labels_path, header=None, names=["label_id", "label_name"])
    class_names = [str(name).strip() for name in labels["label_name"].tolist()]
    class_to_idx = {name: index for index, name in enumerate(class_names)}

    dataset = dataset.rename(columns={"Image file": "image_file", "Medium": "label", "Subset": "subset"})
    dataset["label"] = dataset["label"].map(lambda value: str(value).strip())
    dataset["image_path"] = dataset["image_file"].map(lambda value: str((image_root / str(value)).resolve()))
    dataset["label_id"] = dataset["label"].map(class_to_idx)

    missing = dataset.loc[~dataset["image_path"].map(lambda value: Path(value).exists())]
    if not missing.empty:
        raise FileNotFoundError(f"{len(missing)} images listed in metadata were not found under {image_root}.")

    for split_name in ("train", "val", "test"):
        split_frame = dataset.loc[dataset["subset"] == split_name, ["image_path", "label", "label_id"]].copy()
        split_frame.to_csv(output_dir / f"{split_name}.csv", index=False)

    (output_dir / "class_names.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    print("Saved:")
    print(output_dir / "train.csv")
    print(output_dir / "val.csv")
    print(output_dir / "test.csv")
    print(output_dir / "class_names.txt")


if __name__ == "__main__":
    main()
