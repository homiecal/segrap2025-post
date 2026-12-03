import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from torch import nn

from nnunet_extensions.modality_experts.trainers import (
    CONFIGURATION,
    MIXED_TRAINER,
    PLANS,
    nnUNetTrainerDataset008CEResEncM125x2NoMirror,
    nnUNetTrainerDataset008MixedResEncM125NoMirror,
    validate_paired_splits,
)


class ModalityExpertTests(unittest.TestCase):
    def test_rejects_separated_pairs_and_repeated_validation_patients(self):
        pairs = [[f'case{i}_CE', f'case{i}_NC'] for i in range(5)]
        folds = [{'train': [case for group in pairs if group != pair for case in group], 'val': pair.copy()}
                 for pair in pairs]
        validate_paired_splits(folds)
        with self.assertRaisesRegex(ValueError, 'disjoint patient-level'):
            validate_paired_splits([folds[0], folds[0], *folds[2:]])
        folds[0]['train'].append(folds[0]['val'].pop())
        with self.assertRaisesRegex(ValueError, 'missing or duplicated'):
            validate_paired_splits(folds)

    def test_expert_restores_full_state_only_from_same_fold_and_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / f'{MIXED_TRAINER}__{PLANS}__{CONFIGURATION}' / 'fold_2'
            source.mkdir(parents=True)
            record = {'fold': 2, 'split_sha256': 'paired-data', 'modality': 'CE'}
            (source / 'paired_split.json').write_text(json.dumps(dict(record, modality=None)))
            network = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
            checkpoint = {'current_epoch': 125, 'trainer_name': MIXED_TRAINER, 'init_args': {'fold': 2},
                          'network_weights': network.state_dict(), 'optimizer_state': {'momentum': 'preserved'}}
            restored = []
            expert = SimpleNamespace(output_folder_base=root / 'ce', fold=2,
                                     load_checkpoint=restored.append, print_to_log_file=lambda *args: None)
            load = nnUNetTrainerDataset008CEResEncM125x2NoMirror.load_mixed_state
            with patch('nnunet_extensions.modality_experts.trainers.load_checkpoint_file', return_value=checkpoint):
                load(expert, record)
                self.assertIs(restored[0], checkpoint)
                checkpoint['init_args']['fold'] = 1
                with self.assertRaisesRegex(ValueError, 'matching mixed midpoint'):
                    load(expert, record)
            with self.assertRaisesRegex(ValueError, 'patient split does not match'):
                load(expert, dict(record, split_sha256='changed'))

    def test_mixed_and_expert_share_learning_rate_horizon(self):
        rates = []
        for trainer_class, num_epochs in ((nnUNetTrainerDataset008MixedResEncM125NoMirror, 125),
                                          (nnUNetTrainerDataset008CEResEncM125x2NoMirror, 250)):
            trainer = trainer_class.__new__(trainer_class)
            trainer.network = nn.Linear(2, 1)
            trainer.num_epochs = num_epochs
            trainer.initial_lr = 0.01
            trainer.weight_decay = 3e-5
            optimizer, scheduler = trainer.configure_optimizers()
            scheduler.step(125)
            rates.append(optimizer.param_groups[0]['lr'])
        self.assertAlmostEqual(rates[0], 0.01 * 0.5**0.9)
        self.assertEqual(rates[0], rates[1])
