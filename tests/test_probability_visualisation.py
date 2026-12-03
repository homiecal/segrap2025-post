import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import nibabel as nib
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb

from playground.visualise import (
    _label_colors,
    visualise_probability_overlay,
    visualise_volume,
)


class ProbabilityVisualisationTests(unittest.TestCase):
    def test_left_and_right_classes_use_related_colors(self) -> None:
        colors = _label_colors(
            np.array([1, 2, 3, 4]),
            {
                1: "R_II+III+Va",
                2: "L_II+III+Va",
                3: "R_IV+Vb+Vc",
                4: "L_IV+Vb+Vc",
            },
        )
        paired_color_distance = np.linalg.norm(
            np.asarray(to_rgb(colors[0])) - np.asarray(to_rgb(colors[1]))
        )
        different_class_distance = np.linalg.norm(
            np.asarray(to_rgb(colors[0])) - np.asarray(to_rgb(colors[2]))
        )

        self.assertGreater(paired_color_distance, 0)
        self.assertLess(paired_color_distance, different_class_distance)

    def test_volume_view_uses_class_names_in_legend(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image = np.zeros((3, 4, 2), dtype=np.float32)
            mask = np.zeros_like(image, dtype=np.uint8)
            mask[1, 2, 1] = 1
            affine = np.eye(4)
            image_path = root / "image.nii.gz"
            mask_path = root / "mask.nii.gz"
            nib.save(nib.Nifti1Image(image, affine), image_path)
            nib.save(nib.Nifti1Image(mask, affine), mask_path)

            figure, slice_slider = visualise_volume(
                image_path,
                mask_path,
                axis="z",
                initial_slice=1,
                label_names={1: "Organ"},
                show=False,
            )
            try:
                self.assertEqual(
                    [text.get_text() for text in figure.axes[0].get_legend().texts],
                    ["1: Organ"],
                )
                self.assertEqual(len(figure.axes[0].collections), 1)

                slice_slider.value = 0
                self.assertEqual(len(figure.axes[0].collections), 0)
            finally:
                plt.close(figure)

    def test_probability_heatmap_updates_for_class_and_slice(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image = np.zeros((3, 4, 2), dtype=np.float32)
            ground_truth = np.zeros_like(image, dtype=np.uint8)
            ground_truth[1, 2, 1] = 1
            affine = np.eye(4)
            image_path = root / "image.nii.gz"
            ground_truth_path = root / "ground_truth.nii.gz"
            probabilities_path = root / "prediction.npz"
            nib.save(nib.Nifti1Image(image, affine), image_path)
            nib.save(nib.Nifti1Image(ground_truth, affine), ground_truth_path)

            foreground = np.arange(24, dtype=np.float32).reshape(2, 4, 3) / 23
            probabilities = np.stack([1 - foreground, foreground])
            np.savez_compressed(probabilities_path, probabilities=probabilities)

            figure, slice_slider, class_selector = visualise_probability_overlay(
                image_path,
                ground_truth_path,
                probabilities_path,
                {0: "Background", 1: "Organ"},
                axis="z",
                initial_slice=1,
                show=False,
            )
            try:
                np.testing.assert_array_equal(
                    figure.axes[0].images[1].get_array(),
                    probabilities[1, 1].T,
                )

                slice_slider.value = 0
                np.testing.assert_array_equal(
                    figure.axes[0].images[1].get_array(),
                    probabilities[1, 0].T,
                )

                class_selector.value = 0
                np.testing.assert_array_equal(
                    figure.axes[0].images[1].get_array(),
                    probabilities[0, 0].T,
                )
            finally:
                plt.close(figure)


if __name__ == "__main__":
    unittest.main()
