import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import SimpleITK as sitk

from scripts.prepare_lnctv import CONFIG, CORRECTED_NC, DATASET, prepare


class PrepareLNCTVTest(unittest.TestCase):
    def test_stage_release_with_archived_corrections(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            release = root / "release"
            internal = release / "Internal_Cohort"
            corrected = root / "corrected"
            corrected.mkdir()
            folds = json.loads((CONFIG / "splits_final.json").read_text())
            cases = set(folds[0]["train"] + folds[0]["val"])
            train_patients = {case.rsplit("_", 1)[0] for case in cases}
            self.assertEqual(len(train_patients), 118)
            for split, patients in (("Tr", train_patients), ("Ts", range(30))):
                images = internal / f"images{split}"
                labels = internal / f"labels{split}"
                images.mkdir(parents=True)
                labels.mkdir()
                for patient in patients:
                    for channel in ("0000", "0001"):
                        (images / f"{patient}_{channel}.nii.gz").touch()
                    (labels / f"{patient}.nii.gz").touch()
            for patient in CORRECTED_NC:
                for channel in ("0000", "0001"):
                    scan = sitk.Image([4, 5, 6], sitk.sitkInt16)
                    sitk.WriteImage(scan, str(internal / "imagesTr" / f"{patient}_{channel}.nii.gz"))
                (corrected / f"{patient}_NC_0000.nii.gz").touch()
            for cohort in range(1, 5):
                for folder in ("imagesTs", "labelsTs"):
                    (release / f"Testing_Cohort_{cohort}" / folder).mkdir(parents=True)

            auto = root / "auto"
            with patch("scripts.prepare_lnctv._register_and_resample", side_effect=lambda ce, nc: ce + 7) as register:
                prepare(release, auto, root / "auto-preprocessed")
                self.assertEqual(register.call_count, 2)
            for patient in CORRECTED_NC:
                image = auto / DATASET / "imagesTr" / f"{patient}_NC_0000.nii.gz"
                self.assertEqual(sitk.ReadImage(str(image))[0, 0, 0], 7)

            raw = root / "raw"
            preprocessed = root / "preprocessed"
            prepare(release, raw, preprocessed, corrected)
            prepare(release, raw, preprocessed, corrected)
            images = raw / DATASET / "imagesTr"
            self.assertEqual(len(list(images.iterdir())), 236)
            for patient in CORRECTED_NC:
                name = f"{patient}_NC_0000.nii.gz"
                self.assertEqual((images / name).resolve(), corrected / name)
            self.assertEqual(len(list((raw / DATASET / "imagesTs").iterdir())), 60)
            self.assertEqual(json.loads((preprocessed / DATASET / "splits_final.json").read_text()), folds)
            self.assertEqual((raw / "Dataset003_Testing_Cohort_2_NC").resolve(), release / "Testing_Cohort_2")
