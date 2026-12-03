"""NoMirror trainers for SegRap2023 OAR pretraining."""

from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs_NoMirroring import (
    nnUNetTrainer_250epochs_NoMirroring,
)


class nnUNetTrainer_1000epochs_NoMirroring(nnUNetTrainer_250epochs_NoMirroring):
    def __init__(self, plans, configuration, fold, dataset_json, device):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000
