
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from BiFPN import BiFPN
from dat2d import DeformableAttention2D
from convgru import ConvGRU


class Optispa(nn.Module):

    def __init__(
        self,
        c3,
        c4,
        c5,
        num_classes,
        modulation=None,
        offset_dims=256,
        Scale=None,
        offset_kernel_size=6,
        downsample_factor=4,
        offset_scale=4,
    ):
        super().__init__()

        # --------------------------------------------------
        # 1. Vision Encoder
        # --------------------------------------------------

        self.backbone = models.convnext_small(
            weights=models.ConvNeXt_Small_Weights.DEFAULT
        )

        self.bifpn = BiFPN((c3, c4, c5))

        # --------------------------------------------------
        # 2. Multiscale Feature Fusion
        # --------------------------------------------------

        # ConvNeXt Small stage channels:
        # C3 = 192, C4 = 384, C5 = 768
        # BiFPN output channels must be confirmed separately.

        self.conv_fusion = nn.Conv2d(
            320 * 3,
            320,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.dat_projection = nn.Conv2d(
            320,
            256,
            kernel_size=1
        )

        self.temporal_down = nn.Conv2d(
            256,
            256,
            kernel_size=3,
            stride=2,
            padding=1
        )

        # --------------------------------------------------
        # 3. Spatial Deformable Attention
        # --------------------------------------------------

        self.dat = DeformableAttention2D(
            dim=256,
            dim_head=32,
            heads=4,
            dropout=0.05,
            downsample_factor=downsample_factor,
            offset_scale=offset_scale,
            offset_groups=2,
            offset_kernel_size=offset_kernel_size,
            group_queries=True,
            group_key_values=True
        )

        # --------------------------------------------------
        # 4. Temporal Modeling
        # --------------------------------------------------

        self.convgru = ConvGRU(
            256,
            256
        )

        # --------------------------------------------------
        # 5. Optional External Offset Modulation
        # --------------------------------------------------

        self.modulate_head = None

        if modulation is not None:

            if Scale is None:
                raise ValueError(
                    "Scale must be provided when modulation is enabled."
                )

            self.modulate_head = nn.Sequential(

                nn.Conv2d(
                    offset_dims,
                    offset_dims,
                    kernel_size=offset_kernel_size,
                    groups=offset_dims,
                    stride=downsample_factor,
                    padding=(offset_kernel_size - downsample_factor) // 2
                ),

                nn.GELU(),

                nn.Conv2d(
                    offset_dims,
                    2,
                    kernel_size=1,
                    bias=False
                ),

                nn.Tanh(),

                Scale(offset_scale)
            )

        # --------------------------------------------------
        # 6. Classification Head
        # --------------------------------------------------

        self.classify_head = nn.Linear(
            256,
            num_classes
        )

    # ======================================================
    # Forward
    # ======================================================

    def forward(self, cam_input):

        # Input:
        # [B, T, C, H, W]

        B, T, C, H, W = cam_input.shape

        # --------------------------------------------------
        # 1. Flatten temporal dimension for vision encoding
        # --------------------------------------------------

        x = cam_input.reshape(
            B * T,
            C,
            H,
            W
        )

        # --------------------------------------------------
        # 2. ConvNeXt Feature Extraction
        # --------------------------------------------------

        pyramid_features = []

        for i, feature in enumerate(self.backbone.features):

            x = feature(x)

            if i == 3:
                pyramid_features.append(x)

            elif i == 5:
                pyramid_features.append(x)

            elif i == 7:
                pyramid_features.append(x)

        c3, c4, c5 = pyramid_features

        # --------------------------------------------------
        # 3. BiFPN
        # --------------------------------------------------

        bifpn_out = self.bifpn(
            [c3, c4, c5]
        )

        # Align all pyramid levels spatially

        target_size = bifpn_out[0].shape[-2:]

        aligned_features = [

            F.interpolate(
                level,
                size=target_size,
                mode="bilinear",
                align_corners=False
            )

            for level in bifpn_out

        ]

        # Concatenate multiscale features

        fused = torch.cat(
            aligned_features,
            dim=1
        )

        fused = self.conv_fusion(fused)

        # --------------------------------------------------
        # 4. Feature Projection
        # --------------------------------------------------

        projected = self.dat_projection(fused)

        projected = self.temporal_down(projected)

        # --------------------------------------------------
        # 5. Restore Temporal Dimension
        # --------------------------------------------------

        _, channels, height, width = projected.shape

        projected = projected.reshape(
            B,
            T,
            channels,
            height,
            width
        )

        # --------------------------------------------------
        # 6. Spatial DAT
        # --------------------------------------------------

        # Apply 2D DAT independently to each frame.
        # [B, T, C, H, W] -> [B*T, C, H, W]

        dat_input = projected.reshape(
            B * T,
            channels,
            height,
            width
        )

        # Spatial deformable attention

        dat_out = self.dat(dat_input)

        # Restore temporal dimension

        dat_seq = dat_out.reshape(
            B,
            T,
            dat_out.size(1),
            dat_out.size(2),
            dat_out.size(3)
        )

        # --------------------------------------------------
        # 7. Temporal ConvGRU
        # --------------------------------------------------

        # Assumes ConvGRU accepts [B, T, C, H, W]
        # and returns a sequence of hidden states.

        gru_out = self.convgru(dat_seq)

        # Support the original ConvGRU return convention.
        temporal_awareness = (
            gru_out[0]
            if isinstance(gru_out, tuple)
            else gru_out
        )

        # --------------------------------------------------
        # 8. Temporal-Spatial Global Pooling
        # --------------------------------------------------

        # [B, T, C, H, W] -> [B, C]

        temporal_awareness = temporal_awareness.mean(
            dim=(1, 3, 4)
        )

        # --------------------------------------------------
        # 9. Classification
        # --------------------------------------------------

        classify_out = self.classify_head(
            temporal_awareness
        )

        return classify_out
