import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchdiffeq import odeint_adjoint as odeint  # Neural ODE integration
from BiFPN import BiFPN
from dat2d import DeformableAttention2D
from convgru import ConvGRU


## SOTA Vision Encoder in latency-performance trade-off ##

convnext = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)

class PolicyScaffold(nn.Module):
    def __init__(self, in_channels, offset_kernel_size, downsample_factor, offset_dims, Scale):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, offset_kernel_size, groups=in_channels,
                      stride=downsample_factor, padding=(offset_kernel_size - downsample_factor)//2),
            nn.GELU(),
            nn.Conv2d(in_channels, 2, 1, bias=False),
            nn.Tanh(),
            Scale(offset_dims)
        )
    def forward(self, x):
        return self.net(x)

class ODEFunc(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1)
        )
    def forward(self, t, x):
        return self.net(x)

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
        
        self.yaw_head = nn.Linear(256, 1)
        self.collision_head = nn.Linear(256, 1)

        # Neural ODE function for boosting temporal features
        self.ode_func = ODEFunc(256)

        ## Assume this head forks out of the policy NN ##
        self.modulate_head = PolicyScaffold(offset_dims, offset_kernel_size, downsample_factor, offset_dims, Scale)

        # Small scaffolding policy NN that has same modulation head
        self.policy_nn = PolicyScaffold(offset_dims, offset_kernel_size, downsample_factor, offset_dims, Scale)

        # Real recurrent policy that sees spatio-temporal history
        self.policy_rnn = nn.LSTM(256, 256, batch_first=True)

        # Policy head for offsets
        self.policy_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 2 * offset_dims * offset_dims)  # flattened offset map
        )

        # New: Project policy hidden state to modulate queries in DAT
        self.query_modulation = nn.Sequential(
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, 256)
        )

    def forward(self, cam_input):
        B, T, C, H, W = cam_input.size()
        
        if C == 1:
            cam_input = cam_input.repeat(1, 1, 3, 1, 1)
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

        # === Iterative Policy: sees spatio-temporal history and conditions both offsets and queries ===
        dat_seq = []
        offsets_list = []
        hidden = None  # LSTM hidden state for spatio-temporal history

        for t in range(T):
            x_t = cache_projected[:, t]  # (B, 256, H', W')

            # Policy RNN sees current frame (global pooled) + history
            policy_input = x_t.mean(dim=[2, 3])  # (B, 256)
            lstm_out, hidden = self.policy_rnn(policy_input.unsqueeze(1), hidden)
            policy_state = lstm_out.squeeze(1)  # (B, 256)

            # Predict offsets from policy state (where to look next)
            offset_logits = self.policy_head(policy_state)
            offsets = offset_logits.view(B, 2, x_t.size(2), x_t.size(3))
            offsets = torch.tanh(offsets)

            offsets_list.append(offsets)

            # === Condition Queries on spatio-temporal policy state ===
            query_mod = self.query_modulation(policy_state)  # (B, 256)
            # Broadcast and add to features (simple but effective conditioning)
            query_mod = query_mod.view(B, 256, 1, 1).expand(-1, -1, x_t.size(2), x_t.size(3))
            x_t_conditioned = x_t + query_mod   # policy-conditioned features for queries

            # Apply DAT with policy-chosen offsets + policy-conditioned queries
            offsets_flat = offsets
            dat_t = self.dat(x_t_conditioned, to_offsets=lambda q: offsets_flat)
            dat_seq.append(dat_t)

        # Stack results
        dat_seq = torch.stack(dat_seq, dim=1)        # (B, T, 256, H', W')
        offsets = torch.stack(offsets_list, dim=1)   # (B, T, 2, H', W')

        # Optional scaffold policy modulation (forked from policy NN)
        policy_offsets_flat = self.policy_nn(dat_seq.view(B*T, 256, dat_seq.size(3), dat_seq.size(4)))
        policy_offsets = policy_offsets_flat.view(B, T, 2, dat_seq.size(3), dat_seq.size(4))

        # Neural ODE boost over DAT sequence
        B_seq, T_seq, C_seq, H_seq, W_seq = dat_seq.size()
        dat_seq_ode = []
        for t in range(T_seq):
            dat_t = dat_seq[:, t]
            t_span = torch.tensor([0, 1], dtype=dat_t.dtype, device=dat_t.device)
            dat_t_ode = odeint(self.ode_func, dat_t, t_span, method='rk4')[1]
            dat_seq_ode.append(dat_t_ode)
        dat_seq_boosted = torch.stack(dat_seq_ode, dim=1)

        # Temporal modeling with ConvGRU
        temporal_awareness = self.convgru(dat_seq)[0]
        temporal_awareness = temporal_awareness.mean(dim=[1, 3, 4])

        yaw_rate = self.yaw_head(temporal_awareness)
        collision_logits = self.collision_head(temporal_awareness)
        
        return {
    "yaw_rate": yaw_rate,
    "collision_logits": collision_logits,
}