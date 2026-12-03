"""The two residual RGConv experiments on the planned 3D plain nnU-Net."""

from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs_NoMirroring import (
    nnUNetTrainer_250epochs_NoMirroring,
)

from .rgconv import replace_decoder_convolutions, replace_encoder_convolutions


class _ResidualRGConvTrainer(nnUNetTrainer_250epochs_NoMirroring):
    @classmethod
    def build_network_architecture(
        cls, plans_manager, configuration_manager, num_input_channels,
        num_output_channels, enable_deep_supervision=True,
    ):
        model = super().build_network_architecture(
            plans_manager, configuration_manager, num_input_channels,
            num_output_channels, enable_deep_supervision,
        )
        return cls.replace_convolutions(model)


class nnUNetTrainerSegRapResidualGatedEncoder_NoMirror(_ResidualRGConvTrainer):
    replace_convolutions = staticmethod(replace_encoder_convolutions)


class nnUNetTrainerSegRapResidualGatedDecoder_NoMirror(_ResidualRGConvTrainer):
    replace_convolutions = staticmethod(replace_decoder_convolutions)
