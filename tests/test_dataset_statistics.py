import csv
import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from playground.dataset_statistics import (
    analyse_label_array,
    generate_dataset_statistics,
)


class DatasetStatisticsTests(unittest.TestCase):
    def test_analyse_label_array_counts_voxels_and_slice_extents(self) -> None:
        labels = np.zeros((4, 5, 6), dtype=np.int16)
        labels[1, 2, 3] = 1
        labels[2, 3, 4] = 2

        row, counts = analyse_label_array("case", labels)

        self.assertEqual(counts, {0: 118, 1: 1, 2: 1})
        self.assertEqual(row["foreground_voxels"], 2)
        self.assertEqual(row["first_foreground_x_slice"], 1)
        self.assertEqual(row["last_foreground_x_slice"], 2)
        self.assertEqual(row["first_foreground_y_slice"], 2)
        self.assertEqual(row["last_foreground_y_slice"], 3)
        self.assertEqual(row["first_foreground_z_slice"], 3)
        self.assertEqual(row["last_foreground_z_slice"], 4)
        self.assertEqual(row["background_slices_z"], 4)

    def test_generate_reports_include_empty_cases_and_pooled_proportions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            labels_directory = root / "labels"
            output_directory = root / "reports"
            labels_directory.mkdir()
            populated = np.zeros((4, 5, 6), dtype=np.int16)
            populated[1, 2, 3] = 1
            empty = np.zeros((2, 2, 2), dtype=np.int16)
            nib.save(nib.Nifti1Image(populated, np.eye(4)), labels_directory / "case_1.nii.gz")
            nib.save(nib.Nifti1Image(empty, np.eye(4)), labels_directory / "case_2.nii.gz")

            report_paths = generate_dataset_statistics(labels_directory, output_directory)

            summary = json.loads(report_paths["summary"].read_text(encoding="utf-8"))
            self.assertEqual(summary["case_count"], 2)
            self.assertEqual(summary["cases_without_foreground"], 1)
            self.assertEqual(summary["total_voxels"], 128)
            self.assertEqual(summary["foreground_voxels"], 1)
            self.assertEqual(summary["axes"]["z"]["background_slices"], 7)

            with report_paths["label_proportions"].open(
                newline="", encoding="utf-8"
            ) as input_file:
                proportions = {
                    int(row["label_id"]): row
                    for row in csv.DictReader(input_file)
                }
            self.assertEqual(int(proportions[1]["voxel_count"]), 1)
            self.assertAlmostEqual(
                float(proportions[1]["proportion_of_all_voxels"]), 1 / 128
            )


if __name__ == "__main__":
    unittest.main()
