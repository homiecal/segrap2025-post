"""Compare nnU-Net summary.json metrics and surface metrics in an Excel workbook.

Run from the repository root with:
    uv run --with openpyxl python playground/compare_model_summaries.py MODEL_DIR [...]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

if __package__:
    from .evaluate_surface_metrics import (
        NSD_TOLERANCE_MM,
        compute_surface_metrics,
    )
else:
    from evaluate_surface_metrics import (
        NSD_TOLERANCE_MM,
        compute_surface_metrics,
    )


def _read_summary(model_dir: Path) -> dict[str, Any]:
    summary_path = model_dir / "summary.json"
    with summary_path.open(encoding="utf-8") as file:
        summary = json.load(file)

    try:
        overall_metrics = _clean_metrics(summary["foreground_mean"])
        overall_by_class = {
            str(label): _clean_metrics(metrics)
            for label, metrics in summary["mean"].items()
        }
        case_results = summary["metric_per_case"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"{summary_path} is missing foreground_mean, mean, or metric_per_case"
        ) from error
    if overall_metrics.get("Dice") is None:
        raise ValueError(f"{summary_path} has no finite foreground_mean.Dice score")

    per_case: dict[str, dict[str, dict[str, float | None]]] = {}
    for result in case_results:
        try:
            case_name = _case_name(result["reference_file"])
            class_metrics = {
                str(label): _clean_metrics(metrics)
                for label, metrics in result["metrics"].items()
            }
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"Invalid per-case result in {summary_path}: {result!r}"
            ) from error

        if case_name in per_case:
            raise ValueError(f"Duplicate case {case_name!r} in {summary_path}")

        per_case[case_name] = class_metrics

    if not per_case:
        raise ValueError(f"No per-case results found in {summary_path}")

    return {
        "label": _model_label(model_dir),
        "summary_path": str(summary_path),
        "overall": overall_metrics,
        "overall_by_class": overall_by_class,
        "per_case": per_case,
    }


def _clean_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    return {str(name): _finite_number(value) for name, value in metrics.items()}


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _is_background_label(label: str) -> bool:
    try:
        return int(label) == 0
    except ValueError:
        return False


def _case_name(reference_file: str) -> str:
    name = Path(reference_file).name
    if name.endswith(".nii.gz"):
        return name[:-7]
    return Path(name).stem


def _model_label(model_dir: Path) -> str:
    return model_dir.name


def _add_surface_metrics(
    model: dict[str, Any],
    labels_dir: Path,
    nsd_tolerance_mm: float,
) -> None:
    model_dir = Path(model["summary_path"]).parent
    surface_by_case = compute_surface_metrics(
        labels_dir, model_dir, nsd_tolerance_mm
    )
    summary_cases = set(model["per_case"])
    surface_cases = set(surface_by_case)
    if summary_cases != surface_cases:
        missing = sorted(summary_cases - surface_cases)
        extra = sorted(surface_cases - summary_cases)
        details = []
        if missing:
            details.append(f"missing surface metrics for: {', '.join(missing)}")
        if extra:
            details.append(f"surface metrics without summary results: {', '.join(extra)}")
        raise ValueError(f"Case files do not match in {model_dir} ({'; '.join(details)})")

    hd95_name = "HD95 (mm)"
    nsd_name = f"NSD ({nsd_tolerance_mm:g} mm)"
    for case_name, class_metrics in surface_by_case.items():
        for class_name, surface_metrics in class_metrics.items():
            case_metrics = model["per_case"][case_name].setdefault(class_name, {})
            case_metrics[hd95_name] = _finite_number(surface_metrics["HD95"])
            case_metrics[nsd_name] = _finite_number(surface_metrics["NSD"])

    class_names = set(model["overall_by_class"])
    class_names.update(
        class_name
        for case in model["per_case"].values()
        for class_name in case
    )
    for class_name in class_names:
        overall_class = model["overall_by_class"].setdefault(class_name, {})
        for metric_name in (hd95_name, nsd_name):
            scores = [
                value
                for case in model["per_case"].values()
                if (
                    value := _finite_number(
                        case.get(class_name, {}).get(metric_name)
                    )
                )
                is not None
            ]
            overall_class[metric_name] = (
                sum(scores) / len(scores) if scores else None
            )

    for metric_name in (hd95_name, nsd_name):
        class_scores = [
            metrics[metric_name]
            for class_name, metrics in model["overall_by_class"].items()
            if not _is_background_label(class_name)
            and metrics.get(metric_name) is not None
        ]
        model["overall"][metric_name] = (
            sum(class_scores) / len(class_scores) if class_scores else None
        )


def create_workbook(
    model_dirs: Sequence[Path],
    output_path: Path,
    labels_dir: Path,
    nsd_tolerance_mm: float = NSD_TOLERANCE_MM,
) -> None:
    if len(model_dirs) < 2:
        raise ValueError("At least two model directories are required")

    models = [_read_summary(model_dir) for model_dir in model_dirs]
    for model in models:
        _add_surface_metrics(model, labels_dir, nsd_tolerance_mm)
    labels = [_model_label(model_dir) for model_dir in model_dirs]
    if len(set(labels)) != len(labels):
        labels = [str(model_dir) for model_dir in model_dirs]
    for model, label in zip(models, labels):
        model["label"] = label

    case_names = sorted(set().union(*(model["per_case"] for model in models)))
    if not case_names:
        raise ValueError("The summaries do not contain any cases to compare")
    class_names = sorted(
        {class_name for model in models for class_name in model["overall_by_class"]}
        | {
            class_name
            for model in models
            for case in model["per_case"].values()
            for class_name in case
        }
    )
    metric_names = sorted(
        {
            metric_name
            for model in models
            for metric_map in (
                [model["overall"]]
                + list(model["overall_by_class"].values())
                + [
                    metrics
                    for case in model["per_case"].values()
                    for metrics in case.values()
                ]
            )
            for metric_name in metric_map
        },
        key=lambda name: (name != "Dice", name != "IoU", name),
    )

    workbook = Workbook()
    overall_sheet = workbook.active
    overall_sheet.title = "Overall"
    overall_sheet.append(["Metric", *labels])
    for metric in metric_names:
        overall_sheet.append(
            [
                f"Foreground mean {metric}",
                *(model["overall"].get(metric) for model in models),
            ]
        )
    overall_sheet.append(["Case count", *(len(model["per_case"]) for model in models)])
    overall_sheet.append(["Summary path", *(model["summary_path"] for model in models)])

    overall_chart = BarChart()
    overall_chart.type = "bar"
    overall_chart.style = 10
    overall_chart.title = "Overall foreground mean Dice"
    overall_chart.y_axis.title = "Metric"
    overall_chart.x_axis.title = "Dice"
    dice_row = 2 + metric_names.index("Dice")
    overall_chart.add_data(
        Reference(
            overall_sheet,
            min_col=2,
            max_col=len(models) + 1,
            min_row=1,
            max_row=dice_row,
        ),
        titles_from_data=True,
    )
    overall_chart.set_categories(
        Reference(
            overall_sheet,
            min_col=1,
            min_row=dice_row,
            max_row=dice_row,
        )
    )
    overall_chart.height = 7
    overall_chart.width = 15
    overall_sheet.add_chart(overall_chart, "F2")
    overall_sheet.freeze_panes = "A2"

    overall_class_sheet = workbook.create_sheet("Overall by class")
    overall_class_sheet.append(["Class", "Metric", *labels])
    for class_name in class_names:
        for metric in metric_names:
            overall_class_sheet.append(
                [
                    class_name,
                    metric,
                    *(
                        model["overall_by_class"].get(class_name, {}).get(metric)
                        for model in models
                    ),
                ]
            )
    overall_class_sheet.freeze_panes = "A2"

    class_dice_sheet = workbook.create_sheet("Dice by class")
    class_dice_sheet.append(["Class", *(model["label"] for model in models)])
    for class_name in class_names:
        class_dice_sheet.append(
            [
                class_name,
                *(
                    model["overall_by_class"].get(class_name, {}).get("Dice")
                    for model in models
                ),
            ]
        )
    class_dice_chart = BarChart()
    class_dice_chart.type = "bar"
    class_dice_chart.style = 10
    class_dice_chart.title = "Overall Dice by class"
    class_dice_chart.y_axis.title = "Class"
    class_dice_chart.x_axis.title = "Dice"
    class_dice_chart.add_data(
        Reference(
            class_dice_sheet,
            min_col=2,
            max_col=len(models) + 1,
            min_row=1,
            max_row=len(class_names) + 1,
        ),
        titles_from_data=True,
    )
    class_dice_chart.set_categories(
        Reference(class_dice_sheet, min_col=1, min_row=2, max_row=len(class_names) + 1)
    )
    class_dice_chart.height = 9
    class_dice_chart.width = 20
    class_dice_sheet.add_chart(class_dice_chart, "F2")
    class_dice_sheet.freeze_panes = "A2"

    per_case_sheet = workbook.create_sheet("Per case metrics")
    per_case_sheet.append(["Case", "Class", "Metric", *labels])
    for case_name in case_names:
        case_classes = sorted(
            {
                class_name
                for model in models
                for class_name in model["per_case"].get(case_name, {})
            }
        )
        for class_name in case_classes:
            for metric in metric_names:
                per_case_sheet.append(
                    [
                        case_name,
                        class_name,
                        metric,
                        *(
                            model["per_case"]
                            .get(case_name, {})
                            .get(class_name, {})
                            .get(metric)
                            for model in models
                        ),
                    ]
                )
    per_case_sheet.freeze_panes = "A2"

    case_dice_sheet = workbook.create_sheet("Dice by case")
    case_dice_sheet.append(["Case", *(model["label"] for model in models)])
    for case_name in case_names:
        case_dice_sheet.append(
            [
                case_name,
                *(
                    _case_foreground_dice(model["per_case"].get(case_name, {}))
                    for model in models
                ),
            ]
        )
    case_dice_chart = BarChart()
    case_dice_chart.type = "bar"
    case_dice_chart.style = 10
    case_dice_chart.title = "Foreground mean Dice by case"
    case_dice_chart.y_axis.title = "Case"
    case_dice_chart.x_axis.title = "Dice"
    case_dice_chart.add_data(
        Reference(
            case_dice_sheet,
            min_col=2,
            max_col=len(models) + 1,
            min_row=1,
            max_row=len(case_names) + 1,
        ),
        titles_from_data=True,
    )
    case_dice_chart.set_categories(
        Reference(case_dice_sheet, min_col=1, min_row=2, max_row=len(case_names) + 1)
    )
    case_dice_chart.height = 12
    case_dice_chart.width = 25
    case_dice_sheet.add_chart(case_dice_chart, "F2")
    case_dice_sheet.freeze_panes = "A2"

    for sheet in workbook.worksheets:
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for column_cells in sheet.columns:
            column_index = column_cells[0].column
            max_length = max(
                (
                    len(str(cell.value))
                    for cell in column_cells
                    if cell.value is not None
                ),
                default=0,
            )
            sheet.column_dimensions[get_column_letter(column_index)].width = min(
                max_length + 2, 60
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)


def _case_foreground_dice(
    class_metrics: dict[str, dict[str, float | None]],
) -> float | None:
    scores = [
        metrics["Dice"]
        for label, metrics in class_metrics.items()
        if not _is_background_label(label) and metrics.get("Dice") is not None
    ]
    return sum(scores) / len(scores) if scores else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dirs",
        nargs="+",
        type=Path,
        help="Model directories containing summary.json (provide at least two)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("predictions/model_comparison.xlsx"),
        help="Output workbook path (default: predictions/model_comparison.xlsx)",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        required=True,
        help="Ground-truth NIfTI directory for surface metrics",
    )
    parser.add_argument(
        "--nsd-tolerance-mm",
        type=float,
        default=NSD_TOLERANCE_MM,
        help="NSD surface-distance tolerance in millimetres (default: 2)",
    )
    args = parser.parse_args()
    if len(args.model_dirs) < 2:
        parser.error("provide at least two model directories")

    create_workbook(
        args.model_dirs,
        args.output,
        args.labels_dir,
        args.nsd_tolerance_mm,
    )
    print(f"Workbook written to {args.output}")


if __name__ == "__main__":
    main()
