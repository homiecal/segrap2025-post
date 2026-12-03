"""Paired Dataset008 training and fold-matched CE/NC adaptation."""

import hashlib
import json
import os
from pathlib import Path

from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs_NoMirroring import (
    nnUNetTrainer_250epochs_NoMirroring,
)
from nnunetv2.utilities.checkpoints import load_checkpoint_file

DATASET = 'Dataset008_Internal_Cohort_CE_NC'
PLANS = 'nnUNetResEncUNetMPlans'
CONFIGURATION = '3d_fullres'
MIXED_TRAINER = 'nnUNetTrainerDataset008MixedResEncM125NoMirror'
MIDPOINT_EPOCH = 125
TOTAL_EPOCHS = 250


def validate_paired_splits(folds):
    def patient_ids(cases):
        modalities = {}
        for case in cases:
            patient, separator, modality = case.rpartition('_')
            if not patient or not separator or modality not in ('CE', 'NC'):
                raise ValueError(f'Expected a paired Dataset008 case ID, got {case!r}')
            modalities.setdefault(patient, set()).add(modality)
        if not cases or len(cases) != len(set(cases)) or any(v != {'CE', 'NC'} for v in modalities.values()):
            raise ValueError('Fold partition contains missing or duplicated paired CTs')
        return set(modalities)

    if len(folds) != 5:
        raise ValueError('Expected five existing Dataset008 folds')
    universe, validated = None, set()
    for fold in folds:
        train, val = map(patient_ids, (fold['train'], fold['val']))
        if train & val or val & validated or (universe is not None and universe != train | val):
            raise ValueError('Dataset008 is not a disjoint patient-level cross-validation split')
        universe = train | val
        validated |= val
    if universe != validated:
        raise ValueError('Some Dataset008 patients are missing from the validation folds')


class nnUNetTrainerDataset008MixedResEncM125NoMirror(nnUNetTrainer_250epochs_NoMirroring):
    modality = None

    def __init__(self, plans, configuration, fold, dataset_json, device):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = MIDPOINT_EPOCH if self.modality is None else TOTAL_EPOCHS

    def configure_optimizers(self):
        optimizer, scheduler = super().configure_optimizers()
        # The mixed phase stops halfway through the same schedule the experts use.
        scheduler.max_steps = TOTAL_EPOCHS
        return optimizer, scheduler

    def split_record(self):
        if (self.plans_manager.dataset_name, self.plans_manager.plans_name, self.configuration_name) != (
            DATASET, PLANS, CONFIGURATION
        ) or self.fold not in range(5):
            raise ValueError('Use Dataset008, nnUNetResEncUNetMPlans, 3d_fullres, and a fold from 0 to 4')
        splits = (Path(self.preprocessed_dataset_folder_base) / 'splits_final.json').read_bytes()
        folds = json.loads(splits)
        validate_paired_splits(folds)
        record = {'fold': self.fold, 'split_sha256': hashlib.sha256(splits).hexdigest(), 'modality': self.modality}
        if os.environ.get('SEGRAP_DATASET008_SPLIT_SHA256', record['split_sha256']) != record['split_sha256']:
            raise ValueError('Dataset008 split changed after job submission')
        path = Path(self.output_folder) / 'paired_split.json'
        if path.exists() and json.loads(path.read_text()) != record:
            raise ValueError(f'The Dataset008 split differs from the recorded split for {path.parent}')
        return folds[self.fold], record

    def do_split(self):
        expected, _ = self.split_record()
        train, val = super().do_split()
        if set(train) != set(expected['train']) or set(val) != set(expected['val']):
            raise ValueError('nnU-Net returned a different split from the audited Dataset008 fold')
        if self.modality:
            suffix = '_' + self.modality
            train, val = ([case for case in cases if case.endswith(suffix)] for cases in (train, val))
            self.print_to_log_file(f'{self.modality} fold {self.fold}: {len(train)} train, {len(val)} validation')
        return train, val

    def on_train_start(self):
        _, record = self.split_record()
        if self.modality and self.current_epoch == 0:
            self.load_mixed_state(record)
        if self.global_rank == 0:
            path = Path(self.output_folder) / 'paired_split.json'
            path.write_text(json.dumps(record, indent=2) + '\n')
        super().on_train_start()

    def on_train_end(self):
        if self.modality is None:
            # nnU-Net stores current_epoch + 1 and strips optimizer state only in checkpoint_final.
            self.current_epoch -= 1
            try:
                self.save_checkpoint(str(Path(self.output_folder) / 'checkpoint_midpoint.safetensors'))
            finally:
                self.current_epoch += 1
        super().on_train_end()

    def load_mixed_state(self, record):
        mixed = Path(self.output_folder_base).parent / f'{MIXED_TRAINER}__{PLANS}__{CONFIGURATION}'
        source = mixed / f'fold_{self.fold}'
        expected = dict(record, modality=None)
        if json.loads((source / 'paired_split.json').read_text()) != expected:
            raise ValueError(f'Mixed checkpoint fold or patient split does not match expert fold: {source}')
        checkpoint_path = source / 'checkpoint_midpoint.safetensors'
        checkpoint = load_checkpoint_file(str(checkpoint_path))
        if (checkpoint['current_epoch'], checkpoint['trainer_name'], checkpoint['init_args']['fold']) != (
            MIDPOINT_EPOCH, MIXED_TRAINER, self.fold
        ) or 'optimizer_state' not in checkpoint:
            raise ValueError(f'Expected the matching mixed midpoint checkpoint with optimizer state: {checkpoint_path}')
        self.load_checkpoint(checkpoint)
        # Choose best expert checkpoints from expert validation, not mixed validation.
        self._best_ema = None
        self.print_to_log_file('Resumed network, optimizer, and epoch from', checkpoint_path)


class nnUNetTrainerDataset008CEResEncM125x2NoMirror(nnUNetTrainerDataset008MixedResEncM125NoMirror):
    modality = 'CE'


class nnUNetTrainerDataset008NCResEncM125x2NoMirror(nnUNetTrainerDataset008MixedResEncM125NoMirror):
    modality = 'NC'
