import tempfile
import unittest
from pathlib import Path

from playground.volume_viewers.voxtell import (
    _discover_prediction_cases,
    _prediction_label,
)


class VoxtellPredictionDiscoveryTests(unittest.TestCase):
    def test_discovers_predictions_with_different_suffixes_for_source_image(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "raw"
            predictions_root = root / "predictions"
            dataset_id = "Dataset007_Internal_Cohort_CE"
            image_directory = data_root / dataset_id / "imagesTr"
            prediction_directory = predictions_root / dataset_id / "imagesTr"
            image_directory.mkdir(parents=True)
            prediction_directory.mkdir(parents=True)

            image_path = image_directory / "volume_0001_0000.nii.gz"
            image_path.touch()
            mandible_path = prediction_directory / "volume_0001_0000_mandible.nii.gz"
            mandible_path.touch()
            target_volume_path = prediction_directory / (
                "volume_0001_0000_Right_cervical_lymph_node_clinical_target_volume_"
                "encompassing_levels_II__III_and_Va_.nii.gz"
            )
            target_volume_path.touch()
            (prediction_directory / "unmatched_prediction.nii.gz").touch()

            dataset_cases = _discover_prediction_cases(
                data_root, predictions_root, prediction_suffix=None
            )

        cases = dataset_cases[dataset_id]
        self.assertEqual(len(cases), 2)
        self.assertEqual({case[2] for case in cases}, {image_path})
        self.assertEqual(
            {case[3].name for case in cases},
            {mandible_path.name, target_volume_path.name},
        )
        target_case = next(case for case in cases if case[3] == target_volume_path)
        self.assertEqual(
            _prediction_label(target_case[1], target_case[3]),
            "Right cervical lymph node clinical target volume encompassing levels II III and Va",
        )

    def test_prediction_suffix_can_still_limit_discovery(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "raw"
            predictions_root = root / "predictions"
            dataset_id = "Dataset007_Internal_Cohort_CE"
            image_directory = data_root / dataset_id / "imagesTr"
            prediction_directory = predictions_root / dataset_id / "imagesTr"
            image_directory.mkdir(parents=True)
            prediction_directory.mkdir(parents=True)
            (image_directory / "volume_0001_0000.nii.gz").touch()
            (prediction_directory / "volume_0001_0000_mandible.nii.gz").touch()
            (prediction_directory / "volume_0001_0000_other.nii.gz").touch()

            dataset_cases = _discover_prediction_cases(
                data_root, predictions_root, prediction_suffix="_mandible"
            )

        self.assertEqual(
            [case[3].name for case in dataset_cases[dataset_id]],
            ["volume_0001_0000_mandible.nii.gz"],
        )


if __name__ == "__main__":
    unittest.main()
