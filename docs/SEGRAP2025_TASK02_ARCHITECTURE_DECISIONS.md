# RGConv and the ResEnc-M baseline

The encoder-only and decoder-only experiments use separate 3D plain nnU-Net backbones. Both replace individual convolution slots with the same residual RGConv block. The encoder replaces all stage convolution slots. The decoder replaces the 3×3×3 and 1×3×3 stage convolutions. The feature widths, strides, spatial kernels and U-Net skip concatenations come from the plan. [RGConv blocks](../nnunet_extensions/segrap2025/rgconv.py)

| Experiment | Input to the local block | Output from the convolution slot |
|---|---|---|
| Residual RGConv encoder | Encoder stage features | `z + gamma * gate(z)` |
| Residual RGConv decoder | Decoder features, including concatenated encoder features at stage entry | `z + gamma * gate(z)` |

Here `z` is the input after matching the planned output channels and stride. Matching shapes use an identity. A width or stride change uses a learned 1×1×1 convolution. Both branches use the same projected tensor. Each output channel has its own trainable `gamma`, initialized to `1e-6`. The surrounding nnU-Net block applies its configured normalization and activation after the convolution slot.

## Inside the gate

For a 32-channel input, a 1×1×1 convolution produces 64 channels. The first 16 form the initial features. A depthwise spatial convolution processes the remaining 48 channels, scales them by one third, and splits them into gates of 16 and 32 channels. The first gate multiplies the initial features. A pointwise convolution widens the product to 32 channels, the second gate multiplies it again, and a final pointwise convolution produces the output. This multiplication lets the response at a voxel depend on features in its spatial neighborhood. [Gate forward pass](../nnunet_extensions/segrap2025/rgconv.py)
