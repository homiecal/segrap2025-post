import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
from openpyxl import load_workbook

from playground.compare_model_summaries import create_workbook


class CompareModelSummariesTests(unittest.TestCase):
    def test_workbook_includes_surface_metrics_alongside_summary_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            labels_dir = root / "labels"
            labels_dir.mkdir()
            model_dirs = [root / "model-a", root / "model-b"]
            for model_dir in model_dirs:
                model_dir.mkdir()

            reference = np.zeros((10, 10, 10), dtype=np.int16)
            reference[2:5, 2:5, 2:5] = 1
            predictions = [reference.copy(), np.zeros_like(reference)]
            predictions[1][3:6, 2:5, 2:5] = 1
            affine = np.eye(4)
            reference_path = labels_dir / "case_1.nii.gz"
            nib.save(nib.Nifti1Image(reference, affine), reference_path)

            for model_dir, prediction, dice, iou in zip(
                model_dirs, predictions, (0.9, 0.8), (0.82, 0.7)
            ):
                nib.save(
                    nib.Nifti1Image(prediction, affine),
                    model_dir / reference_path.name,
                )
                summary = {
                    "foreground_mean": {"Dice": dice, "IoU": iou},
                    "mean": {"1": {"Dice": dice, "IoU": iou}},
                    "metric_per_case": [
                        {
                            "reference_file": str(reference_path),
                            "metrics": {"1": {"Dice": dice, "IoU": iou}},
                        }
                    ],
                }
                (model_dir / "summary.json").write_text(
                    json.dumps(summary), encoding="utf-8"
                )

            output_path = root / "comparison.xlsx"
            create_workbook(model_dirs, output_path, labels_dir)

            workbook = load_workbook(output_path, data_only=True)
            overall = {
                row[0]: (row[1], row[2])
                for row in workbook["Overall"].iter_rows(
                    min_row=2, max_col=3, values_only=True
                )
            }
            self.assertEqual(overall["Foreground mean Dice"], (0.9, 0.8))
            self.assertEqual(overall["Foreground mean IoU"], (0.82, 0.7))
            self.assertEqual(overall["Foreground mean HD95 (mm)"], (0.0, 1.0))
            self.assertEqual(overall["Foreground mean NSD (2 mm)"], (1.0, 1.0))

            per_case = {
                (row[0], row[1], row[2]): (row[3], row[4])
                for row in workbook["Per case metrics"].iter_rows(
                    min_row=2, max_col=5, values_only=True
                )
            }
            self.assertEqual(
                per_case[("case_1", "1", "HD95 (mm)")], (0.0, 1.0)
            )
            self.assertEqual(
                per_case[("case_1", "1", "NSD (2 mm)")], (1.0, 1.0)
            )


if __name__ == "__main__":
    unittest.main()
