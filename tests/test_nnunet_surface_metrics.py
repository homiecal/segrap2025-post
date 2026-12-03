import unittest

import numpy as np
from surface_distance import compute_surface_dice_at_tolerance, compute_surface_distances

from nnunetv2.evaluation.evaluate_predictions import compute_metrics, compute_surface_metrics
from playground.evaluate_surface_metrics import _binary_surface_metrics


class NNUNetSurfaceMetricsTests(unittest.TestCase):
    def test_matches_monai_hd95_and_deepmind_nsd(self):
        rng = np.random.default_rng(42)
        for shape in ((12, 14), (9, 12, 14)):
            reference = rng.random(shape) > 0.7
            prediction = rng.random(shape) > 0.8
            spacing = np.arange(1, len(shape) + 1, dtype=float)
            hd95, nsd = compute_surface_metrics(reference, prediction, spacing)
            expected_hd95, voxel_nsd = _binary_surface_metrics(reference, prediction, spacing)
            distances = compute_surface_distances(reference, prediction, spacing)
            expected_nsd = compute_surface_dice_at_tolerance(distances, 2.0)
            self.assertAlmostEqual(hd95, expected_hd95, places=5)
            self.assertAlmostEqual(nsd, expected_nsd)
            self.assertNotAlmostEqual(nsd, voxel_nsd)

    def test_spacing_tolerance_and_empty_masks(self):
        reference = np.zeros((5, 5, 5), dtype=bool)
        prediction = reference.copy()
        self.assertTrue(np.isnan(compute_surface_metrics(reference, prediction, (3, 1, 1))).all())
        reference[1, 2, 2] = True
        _, nsd = compute_surface_metrics(reference, prediction, (3, 1, 1))
        self.assertEqual(nsd, 0)
        prediction[3, 2, 2] = True
        self.assertEqual(compute_surface_metrics(reference, prediction, (3, 1, 1)), (6, 0))
        prediction[:] = False
        prediction[2, 2, 2] = True
        self.assertEqual(compute_surface_metrics(reference, prediction, (2, 1, 1)), (2, 1))

    def test_reader_integration_regions_and_ignore_label(self):
        reference = np.zeros((1, 5, 5, 5), dtype=np.uint8)
        reference[0, 1, 2, 2] = 1
        reference[0, 4, 4, 4] = 255
        prediction = reference.copy()
        prediction[0, 4, 4, 4] = 2

        class Reader:
            def read_seg(self, path):
                return (reference if path == 'ref' else prediction), {'spacing': (3, 1, 1)}

        metrics = compute_metrics('ref', 'pred', Reader(), [1, (1, 2), 3], 255)['metrics']
        for label in (1, (1, 2)):
            self.assertEqual(metrics[label]['HD95'], 0)
            self.assertEqual(metrics[label]['NSD2mm'], 1)
            self.assertEqual(metrics[label]['Dice'], 1)
        self.assertTrue(np.isnan(metrics[3]['HD95']))


if __name__ == '__main__':
    unittest.main()
