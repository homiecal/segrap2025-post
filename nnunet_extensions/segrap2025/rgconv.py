"""Order-2 RGConv replacements for the convolution slots in a 3D PlainConvUNet."""

from contextlib import nullcontext

import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from dynamic_network_architectures.building_blocks.simple_conv_blocks import (
    ConvDropoutNormReLU,
)
from torch import nn


class RecursiveGatedConv3d(nn.Module):
    """3D adaptation of HorNet's recursive gated convolution [1].

    At order two, the successive gates operate on C/2 and C channels.

    [1] Rao et al., "HorNet: Efficient High-Order Spatial Interactions with
        Recursive Gated Convolutions," NeurIPS 2022, Section 3.
        https://doi.org/10.52202/068431-0752
    """

    def __init__(self, kernel_size, in_channels, order=2, scaling_factor=1 / 3):
        super().__init__()
        if order < 1 or in_channels % (2 ** (order - 1)):
            raise ValueError("Feature width must be divisible by 2**(order - 1) for a positive order")
        self.order = order
        self.scaling_factor = scaling_factor
        self.in_channels = in_channels
        self.dims = [in_channels // (2 ** exponent) for exponent in reversed(range(order))]

        # For order two the input projection produces [C/2 seed | C/2 gate | C gate].
        self.proj_in = nn.Conv3d(in_channels, 2 * in_channels, kernel_size=1)
        self.dw_in_channels = sum(self.dims)
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size,) * 3
        self.dw_conv = nn.Conv3d(
            self.dw_in_channels, self.dw_in_channels, kernel_size,
            groups=self.dw_in_channels, padding=tuple(size // 2 for size in kernel_size),
        )
        self.pw_convs_list = nn.ModuleList(
            nn.Conv3d(source, target, kernel_size=1)
            for source, target in zip(self.dims[:-1], self.dims[1:], strict=True)
        )
        self.proj_out = nn.Conv3d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        seed, gate_inputs = self.proj_in(x).split([self.dims[0], self.dw_in_channels], dim=1)
        spatial_features = self.dw_conv(gate_inputs) * self.scaling_factor
        gates = spatial_features.split(self.dims, dim=1)

        features = seed * gates[0]
        for projection, gate in zip(self.pw_convs_list, gates[1:], strict=True):
            features = projection(features) * gate
        return self.proj_out(features)


class ResidualGatedConv3d(nn.Module):
    """
    Adds residual to the recursive gated conv, with a scaled gate for the projected features.

    Match the planned shape, then add a scaled gate to the projected features.
    """

    def __init__(self, conv: nn.Conv3d):
        super().__init__()
        if conv.out_channels % 2:
            raise ValueError("Order-2 recursive gating requires an even output channel count")

        self.projection = nn.Identity()
        if conv.in_channels != conv.out_channels or conv.stride != (1, 1, 1):
            self.projection = nn.Conv3d(
                conv.in_channels, conv.out_channels, kernel_size=1,
                stride=conv.stride, bias=conv.bias is not None,
            )
        self.gated = RecursiveGatedConv3d(conv.kernel_size, conv.out_channels, order=2)
        self.apply(PlainConvUNet.initialize)
        # One learnable scale per output channel, broadcast over batch and spatial axes.
        self.gamma = nn.Parameter(torch.full((1, conv.out_channels, 1, 1, 1), 1e-6))

    def forward(self, x):
        context, dtype = _gate_precision(x)
        with context:
            z = self.projection(x.to(dtype))
            # Fused evaluation of z + gamma * gate(z) preserves the original rounding.
            return torch.addcmul(z, self.gated(z), self.gamma.to(z.dtype))


def _gate_precision(x):
    """Use BF16 or FP32 for recursive products when the surrounding network uses FP16."""
    device = x.device.type
    if not torch.is_autocast_enabled(device) or torch.get_autocast_dtype(device) != torch.float16:
        return nullcontext(), x.dtype

    if device == "cpu" or (device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)):
        # An outer autocast context may already have cached FP16 weights.
        return torch.autocast(device, dtype=torch.bfloat16, cache_enabled=False), torch.bfloat16
    return torch.autocast(device, enabled=False), torch.float32


def _replace_stage_convolutions(stages, kernel_sizes=None):
    for block in stages.modules():
        if not isinstance(block, ConvDropoutNormReLU):
            continue
        conv = block.conv
        if not isinstance(conv, nn.Conv3d) or (kernel_sizes is not None and conv.kernel_size not in kernel_sizes):
            continue
        replacement = ResidualGatedConv3d(conv)
        # nnU-Net exposes .conv for inspection and runs it through .all_modules in forward.
        for index, layer in enumerate(block.all_modules):
            if layer is conv:
                block.all_modules[index] = replacement
        block.conv = replacement


def replace_encoder_convolutions(model):
    """Gate every encoder conv slot, retaining its surrounding dropout, norm and activation."""
    if not isinstance(model, PlainConvUNet) or model.encoder.conv_op is not nn.Conv3d:
        raise ValueError("Recursive gated encoder requires a 3D PlainConvUNet plan")
    _replace_stage_convolutions(model.encoder.stages)
    return model


def replace_decoder_convolutions(model):
    """Gate the decoder's 3×3 in-plane convolutions after upsampling and skip concatenation."""
    if not isinstance(model, PlainConvUNet) or model.encoder.conv_op is not nn.Conv3d:
        raise ValueError("Recursive gated decoder requires a 3D PlainConvUNet plan")
    _replace_stage_convolutions(model.decoder.stages, ((1, 3, 3), (3, 3, 3)))
    return model
