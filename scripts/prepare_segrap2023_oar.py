"""Build the single-channel SegRap2023 Task001 nnU-Net dataset."""

import argparse
import ast
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from nnunetv2.utilities.crossval_split import generate_crossval_split

DATASET = "Dataset001_SegRap2023_OAR"
CONTRASTS = {"NC": "image.nii.gz", "CE": "image_contrast.nii.gz"}


def read_labels(path: Path) -> dict[str, int]:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "segrap_task001_one_hot_label_names"
            for target in node.targets
        ):
            labels = ast.literal_eval(node.value)
            if sorted(labels.values()) != list(range(1, 55)):
                raise ValueError(f"Expected Task001 IDs 1 through 54 in {path}")
            return {"background": 0, **labels}
    raise ValueError(f"Task001 label key missing from {path}")


def case_names(patient: str) -> list[str]:
    number = patient.removeprefix("segrap_")
    return [f"volume_{number}_{contrast}" for contrast in CONTRASTS]


def prepare(source: Path, raw: Path, preprocessed: Path) -> None:
    scans = source / "SegRap2023_Training_Set_120cases"
    label_root = source / "SegRap2023_Training_Set_120cases_OneHot_Labels"
    label_files = {
        path.name.removesuffix(".nii.gz"): path for path in (label_root / "Task001").glob("*.nii.gz")
    }
    patients = sorted(p.name for p in scans.iterdir() if p.is_dir() and re.fullmatch(r"segrap_\d{4}", p.name))
    if len(patients) != 120 or set(patients) != label_files.keys():
        raise ValueError("Expected exactly 120 matched SegRap2023 scan directories and Task001 label files.")
    if not raw.is_dir():
        raise FileNotFoundError(raw)
    for path in raw.glob("Dataset001_*"):
        raise FileExistsError(f"Dataset ID 001 is already in use at {path}")

    dataset_labels = read_labels(label_root / "one_hot_label_names.txt")
    inputs = []
    for patient in patients:
        mask_path = label_files[patient]
        mask = nib.load(mask_path)
        for case, scan_name in zip(case_names(patient), CONTRASTS.values(), strict=True):
            image_path = scans / patient / scan_name
            image = nib.load(image_path)
            if image.shape != mask.shape or not np.allclose(image.affine, mask.affine, rtol=0, atol=1e-4):
                raise ValueError(f"Geometry mismatch: {image_path} and {mask_path}")
            inputs.append((case, image_path, mask_path))

    patient_folds = generate_crossval_split(patients)
    folds = [
        {key: sorted(case for patient in members for case in case_names(patient)) for key, members in fold.items()}
        for fold in patient_folds
    ]
    splits_file = preprocessed / DATASET / "splits_final.json"
    split_text = json.dumps(folds, indent=2) + "\n"
    if splits_file.exists() and json.loads(splits_file.read_text()) != folds:
        raise ValueError(f"Existing splits have different fold assignments: {splits_file}")

    metadata = {
        "name": DATASET,
        "description": "SegRap2023 Task001 OARs with independent NC and CE cases",
        "channel_names": {"0": "CT"},
        "labels": dataset_labels,
        "numTraining": len(inputs),
        "file_ending": ".nii.gz",
    }
    with tempfile.TemporaryDirectory(prefix=".segrap-oar-", dir=raw) as staging:
        dataset = Path(staging) / DATASET
        images_dir = dataset / "imagesTr"
        labels_dir = dataset / "labelsTr"
        images_dir.mkdir(parents=True)
        labels_dir.mkdir()
        for case, image, mask in inputs:
            shutil.copyfile(image, images_dir / f"{case}_0000.nii.gz")
            shutil.copyfile(mask, labels_dir / f"{case}.nii.gz")
        (dataset / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n")
        splits_file.parent.mkdir(parents=True, exist_ok=True)
        if not splits_file.exists():
            with tempfile.NamedTemporaryFile(mode="w", dir=splits_file.parent, delete=False) as pending:
                pending.write(split_text)
            os.replace(pending.name, splits_file)
        dataset.rename(raw / DATASET)
    print(f"Prepared {len(inputs)} scans from {len(patients)} patients in {raw / DATASET}")
    print(f"Saved {len(folds)} patient-level folds in {splits_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing both extracted training archives")
    parser.add_argument("--raw", type=Path, default=os.environ.get("nnUNet_raw"))
    parser.add_argument("--preprocessed", type=Path, default=os.environ.get("nnUNet_preprocessed"))
    args = parser.parse_args()
    if args.raw is None or args.preprocessed is None:
        parser.error("Set nnUNet_raw and nnUNet_preprocessed or pass both directory options.")
    prepare(args.source, args.raw, args.preprocessed)
