import copy
import unittest

import torch
from dynamic_network_architectures.building_blocks.simple_conv_blocks import (
    ConvDropoutNormReLU,
)
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from test_segrap_architectures import tiny_configuration
from torch import nn

from nnunet_extensions.segrap2025.rgconv import (
    ResidualGatedConv3d,
    replace_decoder_convolutions,
)
from nnunet_extensions.segrap2025.trainers import (
    nnUNetTrainerSegRapResidualGatedDecoder_NoMirror,
)


class ResidualGatedDecoderTests(unittest.TestCase):
    def test_residual_gate_passes_projected_features_when_gamma_is_zero(self):
        conv = ResidualGatedConv3d(nn.Conv3d(4, 8, (1, 3, 3)))
        torch.testing.assert_close(conv.gamma, torch.full((1, 8, 1, 1, 1), 1e-6))
        image = torch.randn(2, 4, 4, 6, 6)
        with torch.no_grad():
            conv.gamma.zero_()
        with torch.autocast('cpu', dtype=torch.float16):
            actual = conv(image)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            expected = conv.projection(image)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.float().square().mean().backward()
        self.assertTrue(torch.isfinite(conv.gamma.grad).all() and conv.gamma.grad.abs().sum() > 0)

    def test_residual_gate_scales_each_output_channel_before_adding_the_shortcut(self):
        for in_channels in (4, 8):
            with self.subTest(in_channels=in_channels):
                layer = ResidualGatedConv3d(nn.Conv3d(in_channels, 4, kernel_size=3))
                with torch.no_grad():
                    layer.gamma.copy_(torch.tensor([0.0, 0.25, -0.5, 1.0]).view_as(layer.gamma))
                x = torch.randn(1, in_channels, 3, 4, 4, requires_grad=True)
                z = layer.projection(x)
                expected = z + layer.gamma * layer.gated(z)
                actual = layer(x)
                torch.testing.assert_close(actual, expected)
                # Channel zero has only the shortcut, so its input gradient must match too.
                actual_grad = torch.autograd.grad(actual[:, 0].sum(), x)[0]
                shortcut_grad = torch.autograd.grad(z[:, 0].sum(), x)[0]
                torch.testing.assert_close(actual_grad, shortcut_grad, rtol=0, atol=0)

    def test_replaces_only_decoder_convolutions_with_3x3_in_plane_kernels(self):
        config = tiny_configuration()
        kwargs = config.configuration['architecture']['arch_kwargs']
        kwargs['kernel_sizes'] = [[1, 3, 3], [1, 1, 1], [3, 3, 3]]
        kwargs.update(dropout_op='torch.nn.Dropout3d', dropout_op_kwargs={'p': 0.1})
        model = nnUNetTrainer.build_network_architecture(None, config, 1, 3, True)
        encoder = copy.deepcopy(model.encoder.state_dict())
        transposed = tuple(model.decoder.transpconvs)
        heads = tuple(model.decoder.seg_layers)
        blocks = [m for m in model.decoder.stages.modules() if isinstance(m, ConvDropoutNormReLU)]
        old = [(b.conv, b.norm, b.dropout, b.nonlin) for b in blocks]
        replace_decoder_convolutions(model)

        for name, parameter in model.encoder.state_dict().items():
            torch.testing.assert_close(parameter, encoder[name])
        self.assertEqual(tuple(model.decoder.transpconvs), transposed)
        self.assertEqual(tuple(model.decoder.seg_layers), heads)
        for block, (conv, norm, dropout, activation) in zip(blocks, old, strict=True):
            self.assertEqual((block.norm, block.dropout, block.nonlin), (norm, dropout, activation))
            self.assertIs(block.all_modules[0], block.conv)
            if conv.kernel_size == (1, 1, 1):
                self.assertIs(block.conv, conv)
            else:
                self.assertIsInstance(block.conv, ResidualGatedConv3d)
                self.assertEqual(block.conv.gated.dw_conv.kernel_size, conv.kernel_size)
                self.assertEqual(block.conv.gated.dw_conv.padding, (0, 1, 1))

    def test_training_and_inference_networks_share_checkpoint_and_gradients(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        trainer = nnUNetTrainerSegRapResidualGatedDecoder_NoMirror
        config = tiny_configuration()
        model = trainer.build_network_architecture(None, config, 1, 3, True)
        self.assertFalse(any(isinstance(m, ResidualGatedConv3d) for m in model.encoder.modules()))
        self.assertEqual(sum(isinstance(m, ResidualGatedConv3d) for m in model.decoder.modules()), 2)
        self.assertTrue(all(isinstance(m, nn.ConvTranspose3d) for m in model.decoder.transpconvs))
        image = torch.randn(2, 1, 16, 32, 32)
        outputs = model(image)
        sum(x.square().mean() for x in outputs).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        inference = trainer.build_network_architecture(None, config, 1, 3, False)
        inference.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(inference.eval()(image), model.eval()(image)[0])
