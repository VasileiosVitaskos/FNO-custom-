import torch
import torch.nn as nn


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.out_channels = out_channels
        self.modes = modes
        # small start values: the einsum below sums over in_channels, plain randn blows the output up
        scale = 1 / (in_channels * out_channels)
        self.weights = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat))

    def forward(self, x):
        n = x.size(-1)
        # rfft of n real points gives only n//2 + 1 frequencies, the rest are mirror copies
        x_ft = torch.fft.rfft(x, dim=-1)
        modes = min(self.modes, x_ft.size(-1))

        out_ft = torch.zeros(x.size(0), self.out_channels, x_ft.size(-1), dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :modes] = torch.einsum("bci,coi->boi", x_ft[:, :, :modes], self.weights[:, :, :modes])

        return torch.fft.irfft(out_ft, n=n)


class FNO1d(nn.Module):
    def __init__(self, modes, width, nt):
        super().__init__()
        self.fc0 = nn.Linear(1, width)
        self.spectral = nn.ModuleList([SpectralConv1d(width, width, modes) for i in range(4)])
        self.skip = nn.ModuleList([nn.Conv1d(width, width, 1) for i in range(4)])
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, nt)
        self.activation = nn.ReLU()

    def forward(self, x):
        # x: [batch, nx, 1]
        x = self.fc0(x)
        x = x.permute(0, 2, 1)  # [batch, width, nx], Conv1d and rfft want channels before space

        for i in range(4):
            x = self.activation(self.spectral[i](x) + self.skip[i](x))

        x = x.permute(0, 2, 1)  # [batch, nx, width]
        x = self.activation(self.fc1(x))
        return self.fc2(x)  # [batch, nx, nt]
