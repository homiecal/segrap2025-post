"""Calculate per-case, per-label HD95 and 2 mm normalized surface Dice.

Run from the repository root with:
    uv run python playground/evaluate_surface_metrics.py \
        --labels-dir /path/to/labelsTs \
        --predictions-dir /path/to/predictions
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance, compute_surface_dice

NSD_TOLERANCE_MM = 2.0


def _nifti_files(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a directory: {directory}")

    files: dict[str, Path] = {}
    for path in sorted((*directory.glob("*.nii.gz"), *directory.glob("*.nii"))):
        case_name = path.name[:-7] if path.name.endswith(".nii.gz") else path.stem
        if case_name in files:
            raise ValueError(
                f"Multiple NIfTI files found for case {case_name!r} in {directory}"
            )
        files[case_name] = path
    return files


def _load_label_map(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    image = nib.load(str(path))
    labels = np.asanyarray(image.dataobj)
    if labels.ndim != 3:
        raise ValueError(f"Expected a 3D label map in {path}, got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        if not np.all(np.isfinite(labels)) or not np.all(labels == np.floor(labels)):
            raise ValueError(f"Label map contains non-integer values: {path}")
        labels = labels.astype(np.int32)

    spacing = np.linalg.norm(image.affine[:3, :3], axis=0)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError(f"Invalid voxel spacing in {path}: {spacing}")
    return labels, spacing, image.affine


def _binary_surface_metrics(
    reference: np.ndarray,
    prediction: np.ndarray,
    spacing: np.ndarray,
    nsd_tolerance_mm: float = NSD_TOLERANCE_MM,
) -> tuple[float, float]:
    if reference.shape != prediction.shape:
        raise ValueError(
            "Reference and prediction shapes differ: "
            f"{reference.shape} != {prediction.shape}"
        )

    reference_present = bool(reference.any())
    prediction_present = bool(prediction.any())
    if not reference_present and not prediction_present:
        return math.nan, math.nan
    if not reference_present or not prediction_present:
        return math.nan, 0.0

    reference_tensor = (
        torch.from_numpy(np.ascontiguousarray(reference)).unsqueeze(0).unsqueeze(0)
    )
    prediction_tensor = (
        torch.from_numpy(np.ascontiguousarray(prediction)).unsqueeze(0).unsqueeze(0)
    )
    spacing_tuple = tuple(float(value) for value in spacing)
    hd95 = compute_hausdorff_distance(
        prediction_tensor,
        reference_tensor,
        include_background=True,
        percentile=95,
        spacing=spacing_tuple,
    )
    nsd = compute_surface_dice(
        prediction_tensor,
        reference_tensor,
        class_thresholds=[nsd_tolerance_mm],
        include_background=True,
        spacing=spacing_tuple,
    )
    return float(hd95[0, 0].item()), float(nsd[0, 0].item())


def compute_surface_metrics(
    labels_dir: Path,
    predictions_dir: Path,
    nsd_tolerance_mm: float = NSD_TOLERANCE_MM,
) -> dict[str, dict[str, dict[str, float]]]:
    if not math.isfinite(nsd_tolerance_mm) or nsd_tolerance_mm <= 0:
        raise ValueError("NSD tolerance must be greater than zero")

    references = _nifti_files(labels_dir)
    predictions = _nifti_files(predictions_dir)
    missing_predictions = sorted(references.keys() - predictions.keys())
    extra_predictions = sorted(predictions.keys() - references.keys())
    if missing_predictions or extra_predictions:
        details = []
        if missing_predictions:
            details.append(
                f"missing predictions for: {', '.join(missing_predictions)}"
            )
        if extra_predictions:
            details.append(
                f"predictions without references: {', '.join(extra_predictions)}"
            )
        raise ValueError("Case files do not match (" + "; ".join(details) + ")")
    if not references:
        raise ValueError(f"No NIfTI cases found in {labels_dir}")

    metrics_by_case: dict[str, dict[str, dict[str, float]]] = {}
    for case_name in sorted(references):
        reference_path = references[case_name]
        prediction_path = predictions[case_name]
        reference, spacing, reference_affine = _load_label_map(reference_path)
        prediction, prediction_spacing, prediction_affine = _load_label_map(
            prediction_path
        )
        if reference.shape != prediction.shape:
            raise ValueError(
                f"Reference and prediction shapes differ for {case_name}: "
                f"{reference.shape} != {prediction.shape}"
            )
        if not np.allclose(reference_affine, prediction_affine, atol=1e-4):
            raise ValueError(f"Reference and prediction geometry differ for {case_name}")
        if not np.allclose(spacing, prediction_spacing, atol=1e-4):
            raise ValueError(f"Reference and prediction spacing differ for {case_name}")

        metrics_by_case[case_name] = {}
        foreground_labels = sorted(
            (set(np.unique(reference)) | set(np.unique(prediction))) - {0}
        )
        for label in foreground_labels:
            hd95, nsd = _binary_surface_metrics(
                reference == label,
                prediction == label,
                spacing,
                nsd_tolerance_mm,
            )
            metrics_by_case[case_name][str(int(label))] = {
                "HD95": hd95,
                "NSD": nsd,
            }
    return metrics_by_case


def evaluate(
    labels_dir: Path,
    predictions_dir: Path,
    output_path: Path,
    nsd_tolerance_mm: float = NSD_TOLERANCE_MM,
) -> None:
    metrics_by_case = compute_surface_metrics(
        labels_dir, predictions_dir, nsd_tolerance_mm
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["case", "label", "hd95_mm", f"nsd_{nsd_tolerance_mm:g}mm"])
        for case_name, class_metrics in metrics_by_case.items():
            for label, metrics in class_metrics.items():
                writer.writerow([case_name, int(label), metrics["HD95"], metrics["NSD"]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels-dir",
        type=Path,
        required=True,
        help="Directory containing ground-truth NIfTI label maps",
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        required=True,
        help="Directory containing nnU-Net prediction NIfTI label maps",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: <predictions-dir>/surface_metrics.csv)",
    )
    parser.add_argument(
        "--nsd-tolerance-mm",
        type=float,
        default=NSD_TOLERANCE_MM,
        help="Surface-distance tolerance for normalized surface Dice (default: 2 mm)",
    )
    args = parser.parse_args()
    output_path = args.output or args.predictions_dir / "surface_metrics.csv"
    evaluate(args.labels_dir, args.predictions_dir, output_path, args.nsd_tolerance_mm)
    print(f"Surface metrics written to {output_path}")


if __name__ == "__main__":
    main()
