import copy
import unittest

import torch
from dynamic_network_architectures.building_blocks.simple_conv_blocks import (
    ConvDropoutNormReLU,
)
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from test_segrap_architectures import tiny_configuration

from nnunet_extensions.segrap2025.rgconv import (
    ResidualGatedConv3d,
    replace_encoder_convolutions,
)
from nnunet_extensions.segrap2025.trainers import (
    nnUNetTrainerSegRapResidualGatedEncoder_NoMirror,
)


class ResidualGatedEncoderTests(unittest.TestCase):
    def test_encoder_adds_scaled_gate_to_projected_features(self):
        layer = ResidualGatedConv3d(torch.nn.Conv3d(4, 8, kernel_size=3, stride=(1, 2, 2)))
        x = torch.randn(1, 4, 3, 6, 6)
        z = layer.projection(x)
        self.assertEqual(tuple(z.shape), (1, 8, 3, 3, 3))
        torch.testing.assert_close(layer.gamma, torch.full_like(layer.gamma, 1e-6))
        with torch.no_grad():
            layer.gamma.fill_(0.25)
        torch.testing.assert_close(layer(x), z + layer.gamma * layer.gated(z))
        with torch.no_grad():
            layer.gamma.zero_()
        torch.testing.assert_close(layer(x), z, rtol=0, atol=0)

    def test_only_encoder_convolutions_change_and_backward_works(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, previous_threads)
        config = tiny_configuration()
        kwargs = config.configuration['architecture']['arch_kwargs']
        kwargs.update(dropout_op='torch.nn.Dropout3d', dropout_op_kwargs={'p': 0.1})
        kwargs['kernel_sizes'][0] = [1, 3, 3]
        model = nnUNetTrainer.build_network_architecture(None, config, 1, 3, True)
        decoder_state = copy.deepcopy(model.decoder.state_dict())
        blocks = [m for m in model.encoder.stages.modules() if isinstance(m, ConvDropoutNormReLU)]
        retained = [(block.dropout, block.norm, block.nonlin) for block in blocks]
        replace_encoder_convolutions(model)
        for block, original in zip(blocks, retained):
            self.assertIsInstance(block.conv, ResidualGatedConv3d)
            self.assertIs(block.all_modules[0], block.conv)
            self.assertEqual((block.dropout, block.norm, block.nonlin), original)
        # decoder.encoder is a shared alias: compare decoder-owned parameters only.
        for name, value in model.decoder.state_dict().items():
            if not name.startswith('encoder.'):
                torch.testing.assert_close(value, decoder_state[name])
        self.assertEqual(blocks[0].conv.gated.dw_conv.kernel_size, (1, 3, 3))
        self.assertEqual(blocks[0].conv.gated.dw_conv.padding, (0, 1, 1))
        self.assertEqual(blocks[1].conv.gated.dw_conv.kernel_size, (3, 3, 3))
        outputs = model(torch.randn(2, 1, 16, 32, 32))
        self.assertEqual([tuple(x.shape) for x in outputs], [(2, 3, 16, 32, 32), (2, 3, 8, 16, 16)])
        sum(x.square().mean() for x in outputs).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters() if p.requires_grad))

    def test_trainer_and_no_deep_supervision(self):
        model = nnUNetTrainerSegRapResidualGatedEncoder_NoMirror.build_network_architecture(
            None, tiny_configuration(), 1, 3, False)
        self.assertFalse(model.decoder.deep_supervision)
        self.assertTrue(any(isinstance(m, ResidualGatedConv3d) for m in model.encoder.modules()))


if __name__ == '__main__':
    unittest.main()
