import torch.nn as nn
import torch

class ConvGRUCell(nn.Module):
    def __init__(self, in_ch, hidden_ch, kernel_size=3):
        super().__init__()
        self.hidden_ch = hidden_ch

        padding = kernel_size // 2
        self.conv_zr = nn.Conv2d(
            in_ch + hidden_ch, 2 * hidden_ch, kernel_size, padding=padding
        )
        self.conv_h = nn.Conv2d(
            in_ch + hidden_ch, hidden_ch, kernel_size, padding=padding
        )

    def forward(self, x, h):
        if h is None:
            h = torch.zeros(
                x.size(0), self.hidden_ch, x.size(2), x.size(3),
                device=x.device
            )

        combined = torch.cat([x, h], dim=1)
        z, r = self.conv_zr(combined).chunk(2, dim=1)
        z, r = torch.sigmoid(z), torch.sigmoid(r)

        combined_r = torch.cat([x, r * h], dim=1)
        h_tilde = torch.tanh(self.conv_h(combined_r))

        h_new = (1 - z) * h + z * h_tilde
        return h_new


class ConvGRU(nn.Module):
    def __init__(self, in_ch, hidden_ch, kernel_size=3):
        super().__init__()
        self.cell = ConvGRUCell(in_ch, hidden_ch, kernel_size)

    def forward(self, x):
        B, T, C, H, W = x.shape
        h = None
        outputs = []

        for t in range(T):
            h = self.cell(x[:, t], h)
            outputs.append(h)

        return torch.stack(outputs, dim=1), h