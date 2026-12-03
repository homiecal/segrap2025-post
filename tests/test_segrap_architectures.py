"""Test discovery and construction from the same extension directory used for training."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager


def tiny_configuration(dimensions=3):
    return ConfigurationManager({
        'patch_size': [16, 32, 32] if dimensions == 3 else [32, 32],
        'architecture': {
            'network_class_name': 'dynamic_network_architectures.architectures.unet.PlainConvUNet',
            'arch_kwargs': {
                'n_stages': 3, 'features_per_stage': [8, 16, 32],
                'conv_op': f'torch.nn.Conv{dimensions}d',
                'kernel_sizes': [[3] * dimensions] * 3,
                'strides': [[1] * dimensions, [2] * dimensions, [2] * dimensions],
                'n_conv_per_stage': [1] * 3, 'n_conv_per_stage_decoder': [1] * 2,
                'conv_bias': True, 'norm_op': f'torch.nn.InstanceNorm{dimensions}d',
                'norm_op_kwargs': {'eps': 1e-5, 'affine': True},
                'dropout_op': None, 'nonlin': 'torch.nn.LeakyReLU',
                'nonlin_kwargs': {'inplace': True},
            },
            '_kw_requires_import': ['conv_op', 'norm_op', 'dropout_op', 'nonlin'],
        },
    })


class TrainerDiscoveryTests(unittest.TestCase):
    def test_post_trainers_are_discoverable_and_rgconv_models_build(self):
        program = """
import json, sys
import torch
from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager
config = ConfigurationManager(json.loads(sys.argv[1]))
torch.set_num_threads(1)
for name in ('ResidualGatedEncoder_NoMirror', 'ResidualGatedDecoder_NoMirror'):
    trainer = recursive_find_trainer_class_by_name('nnUNetTrainerSegRap' + name)
    model = trainer.build_network_architecture(None, config, 1, 3, False)
    with torch.no_grad():
        assert model(torch.zeros(1, 1, 16, 32, 32)).shape == (1, 3, 16, 32, 32)
for name in (
    'nnUNetTrainer_250epochs_NoMirroring',
    'nnUNetTrainer_1000epochs_NoMirroring',
    'nnUNetTrainerDataset008MixedResEncM125NoMirror',
    'nnUNetTrainerDataset008CEResEncM125x2NoMirror',
    'nnUNetTrainerDataset008NCResEncM125x2NoMirror',
):
    assert recursive_find_trainer_class_by_name(name).__name__ == name
"""
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        environment['nnUNet_extTrainer'] = str(Path(__file__).resolve().parents[1] / 'nnunet_extensions')
        result = subprocess.run(
            [sys.executable, '-I', '-c', program, json.dumps(tiny_configuration().configuration)],
            env=environment, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
