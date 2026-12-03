import csv
import math
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from playground.evaluate_surface_metrics import (
    _binary_surface_metrics,
    evaluate,
)


class SurfaceMetricsTests(unittest.TestCase):
    def test_metrics_use_physical_spacing_and_two_millimetre_tolerance(self) -> None:
        reference = np.zeros((8, 8, 8), dtype=bool)
        prediction = np.zeros_like(reference)
        reference[2, 3, 3] = True
        prediction[3, 3, 3] = True

        hd95, nsd = _binary_surface_metrics(
            reference, prediction, np.array([3.0, 1.0, 1.0])
        )

        self.assertEqual(hd95, 3.0)
        self.assertEqual(nsd, 0.0)

    def test_empty_mask_cases_are_explicit(self) -> None:
        empty = np.zeros((4, 4, 4), dtype=bool)
        populated = empty.copy()
        populated[1, 1, 1] = True
        spacing = np.array([1.0, 1.0, 1.0])

        both_empty = _binary_surface_metrics(empty, empty.copy(), spacing)
        one_empty = _binary_surface_metrics(populated, empty, spacing)

        self.assertTrue(math.isnan(both_empty[0]))
        self.assertTrue(math.isnan(both_empty[1]))
        self.assertTrue(math.isnan(one_empty[0]))
        self.assertEqual(one_empty[1], 0.0)

    def test_evaluate_writes_per_case_and_label_csv_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            labels_dir = root / "labels"
            predictions_dir = root / "predictions"
            labels_dir.mkdir()
            predictions_dir.mkdir()
            labels = np.zeros((8, 8, 8), dtype=np.int16)
            labels[1:3, 1:3, 1:3] = 1
            labels[4:6, 4:6, 4:6] = 2
            image = nib.Nifti1Image(labels, np.diag([1.0, 1.0, 3.0, 1.0]))
            nib.save(image, labels_dir / "case_1.nii.gz")
            nib.save(image, predictions_dir / "case_1.nii.gz")
            output_path = root / "metrics.csv"

            evaluate(labels_dir, predictions_dir, output_path)

            with output_path.open(newline="", encoding="utf-8") as output_file:
                rows = list(csv.DictReader(output_file))
            self.assertEqual([row["label"] for row in rows], ["1", "2"])
            self.assertTrue(all(float(row["hd95_mm"]) == 0.0 for row in rows))
            self.assertTrue(all(float(row["nsd_2mm"]) == 1.0 for row in rows))


if __name__ == "__main__":
    unittest.main()
