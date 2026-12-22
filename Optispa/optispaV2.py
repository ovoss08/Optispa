import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from BiFPN import BiFPN
from dat2d import DeformableAttention2D
from convgru import ConvGRU


## SOTA Vision Encoder in latency-performance trade-off ##

convnext = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)

class Optispa(nn.Module):
    def __init__(self, c3, c4, c5, num_classes, modulation, offset_dims, Scale, 
                 offset_kernel_size=6, downsample_factor=4, offset_scale=4):
        super().__init__()

        ## Equivalent To Deep Embedding Network Priors ##

        self.backbone = convnext
        self.bifpn = BiFPN((c3, c4, c5))
        self.conv_fusion = nn.Conv2d(320, 320, 3, 1, 1)
        self.dat_projection = nn.Conv2d(320, 256, 1)
        self.temporal_down = nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1)


        """ Scaling Laws can be applicable on the number of spatial DAT blocks 
            with less compute than spatiotemporal transformers blocks, 
            and with more robust temporal causal consistency
            by using ConvGRUs for temporal modeling instead """
    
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

        self.convgru = ConvGRU(256, 256)
        self.classify_head = nn.Linear(256, num_classes)


        ## Assume this head forks out of the policy NN ##
        self.modulate_head = nn.Sequential(
            nn.Conv2d(offset_dims, offset_dims, offset_kernel_size, groups=offset_dims,
                      stride=downsample_factor, padding=(offset_kernel_size - downsample_factor)//2),
            nn.GELU(),
            nn.Conv2d(offset_dims, 2, 1, bias=False),
            nn.Tanh(),
            Scale(offset_scale)
        )

    def forward(self, cam_input):
        B, T, C, H, W = cam_input.size()
        cam_input = cam_input.view(B*T, C, H, W)

        pyramid_features = []
        feature_cache = []

        # Vision Encoder + Pyramid Network (Deep Embedding Network prior to DAT)
        for i, feature in enumerate(self.backbone.features):
            out = feature(cam_input)
            if i == 3:
                pyramid_features.append(out)  # c3
            elif i == 5:
                pyramid_features.append(out)  # c4
            elif i == 7:
                pyramid_features.append(out)  # c5
            cam_input = out

        c3, c4, c5 = pyramid_features
        bifpn_out = self.bifpn([c3, c4, c5])

        for level in bifpn_out:
            feature_cache.append(F.interpolate(level, size=[bifpn_out[0].size(2), bifpn_out[0].size(2)]))

        cache = torch.cat(feature_cache, dim=1)
        fused_out = self.conv_fusion(cache)
        cache_projected = self.dat_projection(fused_out)
        cache_projected = self.temporal_down(cache_projected)

        # Reshape for time dimension
        cache_projected = cache_projected.view(B, T, cache_projected.size(1), cache_projected.size(2), cache_projected.size(3))

        # Vectorized DAT + modulation
        # Initialize offsets from first timestep
        initial_offsets = self.modulate_head(cache_projected[:, 0])  # (B, 2, H, W)
        offsets = initial_offsets.unsqueeze(1).repeat(1, T, 1, 1, 1)   # (B, T, 2, H, W)

        x_flat = cache_projected.view(B*T, cache_projected.size(2), cache_projected.size(3), cache_projected.size(4))
        offsets_flat = offsets.view(B*T, offsets.size(2), offsets.size(3), offsets.size(4))

        dat_flat = self.dat(x_flat, to_offsets=lambda q: offsets_flat)
        dat_seq = dat_flat.view(B, T, dat_flat.size(1), dat_flat.size(2), dat_flat.size(3))

        # Update offsets in parallel (optional pseudo closed-loop)
        offsets_updated_flat = self.modulate_head(dat_flat)
        offsets = offsets_updated_flat.view(B, T, 2, dat_flat.size(2), dat_flat.size(3))


        # Temporal Alignment + Spatiotemporal Representation Output 
        
        """ Intermediate features from the spatial DAT blocks can be fed to a 
        multilayered ConvGRU unrolled in time, forming a more robust temporal representation """

        # Temporal modeling with ConvGRU
        temporal_awareness = self.convgru(dat_seq)[0]
         
        # Classification head
        temporal_awareness = temporal_awareness.mean(dim=[1,3,4])
        classify_out = self.classify_head(temporal_awareness)

        return classify_out
