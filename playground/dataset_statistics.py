"""Summarise foreground voxels and label extents in a directory of NIfTI masks."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

AXES = {"x": 0, "y": 1, "z": 2}
CASE_FIELDS = [
    "case_id",
    "shape_x",
    "shape_y",
    "shape_z",
    "total_voxels",
    "foreground_voxels",
    "background_voxels",
    "foreground_voxel_fraction",
]
for _axis in AXES:
    CASE_FIELDS.extend(
        (
            f"first_foreground_{_axis}_slice",
            f"last_foreground_{_axis}_slice",
            f"foreground_slices_{_axis}",
            f"background_slices_{_axis}",
            f"foreground_slice_fraction_{_axis}",
        )
    )


def analyse_label_array(
    case_id: str, labels: np.ndarray
) -> tuple[dict[str, Any], Counter[int]]:
    """Return per-case voxel/slice statistics and counts for each label ID."""
    labels = np.asarray(labels)
    if labels.ndim != 3:
        raise ValueError(f"{case_id}: expected a 3D label volume, got shape {labels.shape}")
    if labels.size == 0:
        raise ValueError(f"{case_id}: label volume is empty")
    if not np.issubdtype(labels.dtype, np.number) or not np.all(np.isfinite(labels)):
        raise ValueError(f"{case_id}: labels must be finite numeric values")
    if not np.issubdtype(labels.dtype, np.integer) and not np.all(
        labels == np.floor(labels)
    ):
        raise ValueError(f"{case_id}: labels must contain integer label IDs")

    label_ids, counts = np.unique(labels, return_counts=True)
    voxel_counts: Counter[int] = Counter(
        {int(label_id): int(count) for label_id, count in zip(label_ids, counts)}
    )
    foreground = labels != 0
    foreground_voxels = int(np.count_nonzero(foreground))
    total_voxels = int(labels.size)
    row: dict[str, Any] = {
        "case_id": case_id,
        "shape_x": int(labels.shape[0]),
        "shape_y": int(labels.shape[1]),
        "shape_z": int(labels.shape[2]),
        "total_voxels": total_voxels,
        "foreground_voxels": foreground_voxels,
        "background_voxels": total_voxels - foreground_voxels,
        "foreground_voxel_fraction": foreground_voxels / total_voxels,
    }

    for axis_name, axis_index in AXES.items():
        slice_has_foreground = np.any(
            foreground,
            axis=tuple(index for index in range(3) if index != axis_index),
        )
        occupied_slices = np.flatnonzero(slice_has_foreground)
        occupied_count = int(occupied_slices.size)
        row[f"first_foreground_{axis_name}_slice"] = (
            int(occupied_slices[0]) if occupied_count else None
        )
        row[f"last_foreground_{axis_name}_slice"] = (
            int(occupied_slices[-1]) if occupied_count else None
        )
        row[f"foreground_slices_{axis_name}"] = occupied_count
        row[f"background_slices_{axis_name}"] = (
            int(labels.shape[axis_index]) - occupied_count
        )
        row[f"foreground_slice_fraction_{axis_name}"] = (
            occupied_count / labels.shape[axis_index]
        )

    return row, voxel_counts


def generate_dataset_statistics(
    labels_directory: str | Path, output_directory: str | Path
) -> dict[str, Path]:
    """Write case, label-proportion, and summary reports for NIfTI masks."""
    labels_directory = Path(labels_directory)
    if not labels_directory.is_dir():
        raise NotADirectoryError(f"Label directory does not exist: {labels_directory}")

    label_paths = sorted(
        path
        for pattern in ("*.nii.gz", "*.nii")
        for path in labels_directory.glob(pattern)
    )
    if not label_paths:
        raise ValueError(f"No NIfTI label volumes found in {labels_directory}")

    case_rows = []
    dataset_label_counts: Counter[int] = Counter()
    total_voxels = 0
    for label_path in label_paths:
        label_volume = np.asanyarray(nib.load(str(label_path)).dataobj)
        case_row, label_counts = analyse_label_array(
            _case_id(label_path), label_volume
        )
        case_rows.append(case_row)
        dataset_label_counts.update(label_counts)
        total_voxels += case_row["total_voxels"]

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    cases_path = output_directory / "case_statistics.csv"
    proportions_path = output_directory / "label_voxel_proportions.csv"
    summary_path = output_directory / "summary.json"

    with cases_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CASE_FIELDS)
        writer.writeheader()
        writer.writerows(case_rows)

    foreground_voxels = sum(
        count for label_id, count in dataset_label_counts.items() if label_id != 0
    )
    with proportions_path.open("w", newline="", encoding="utf-8") as output_file:
        fields = [
            "label_id",
            "voxel_count",
            "proportion_of_all_voxels",
            "proportion_of_foreground_voxels",
        ]
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        for label_id, count in sorted(dataset_label_counts.items()):
            writer.writerow(
                {
                    "label_id": label_id,
                    "voxel_count": count,
                    "proportion_of_all_voxels": count / total_voxels,
                    "proportion_of_foreground_voxels": (
                        count / foreground_voxels if label_id != 0 and foreground_voxels else 0
                    ),
                }
            )

    summary = _dataset_summary(
        case_rows, dataset_label_counts, total_voxels, foreground_voxels
    )
    with summary_path.open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2, allow_nan=False)
        output_file.write("\n")

    return {
        "cases": cases_path,
        "label_proportions": proportions_path,
        "summary": summary_path,
    }


def _dataset_summary(
    case_rows: list[dict[str, Any]],
    label_counts: Counter[int],
    total_voxels: int,
    foreground_voxels: int,
) -> dict[str, Any]:
    nonempty_cases = [
        row for row in case_rows if row["foreground_voxels"] > 0
    ]
    axis_summary = {}
    for axis in AXES:
        total_slices = sum(row[f"shape_{axis}"] for row in case_rows)
        foreground_slices = sum(row[f"foreground_slices_{axis}"] for row in case_rows)
        axis_summary[axis] = {
            "total_slices": total_slices,
            "foreground_slices": foreground_slices,
            "background_slices": total_slices - foreground_slices,
            "background_slice_fraction": (
                (total_slices - foreground_slices) / total_slices
            ),
            "first_foreground_slice_distribution": _distribution(
                row[f"first_foreground_{axis}_slice"] for row in nonempty_cases
            ),
            "last_foreground_slice_distribution": _distribution(
                row[f"last_foreground_{axis}_slice"] for row in nonempty_cases
            ),
        }

    return {
        "case_count": len(case_rows),
        "cases_without_foreground": sum(
            row["foreground_voxels"] == 0 for row in case_rows
        ),
        "total_voxels": total_voxels,
        "foreground_voxels": foreground_voxels,
        "background_voxels": total_voxels - foreground_voxels,
        "foreground_voxel_fraction": foreground_voxels / total_voxels,
        "label_voxel_counts": {
            str(label_id): count for label_id, count in sorted(label_counts.items())
        },
        "axes": axis_summary,
    }


def _distribution(values: Any) -> dict[str, float | int] | None:
    values = np.asarray([value for value in values if value is not None], dtype=float)
    if not values.size:
        return None
    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "q25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "q75": float(np.percentile(values, 75)),
        "max": float(np.max(values)),
    }


def _case_id(path: Path) -> str:
    if path.name.endswith(".nii.gz"):
        return path.name[:-7]
    return path.stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_directory", type=Path, help="Directory containing NIfTI masks")
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("dataset_statistics"),
        help="Directory for the CSV and JSON reports (default: dataset_statistics)",
    )
    args = parser.parse_args()
    report_paths = generate_dataset_statistics(
        args.labels_directory, args.output_directory
    )
    for report_name, report_path in report_paths.items():
        print(f"{report_name}: {report_path}")


if __name__ == "__main__":
    main()
