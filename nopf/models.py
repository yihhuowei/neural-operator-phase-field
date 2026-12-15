"""Fourier neural operator (Li et al., ICLR 2021) and a CNN baseline, in plain PyTorch."""
import torch
import torch.nn as nn


class SpectralConv1d(nn.Module):
    """Multiply the lowest `modes` Fourier coefficients by learned complex matrices."""

    def __init__(self, c_in, c_out, modes):
        super().__init__()
        self.modes = modes
        scale = 1 / (c_in * c_out)
        self.w = nn.Parameter(scale * torch.randn(c_in, c_out, modes, dtype=torch.cfloat))

    def forward(self, x):  # x: (batch, c, n)
        xf = torch.fft.rfft(x)
        out = torch.zeros(x.shape[0], self.w.shape[1], xf.shape[-1], dtype=torch.cfloat, device=x.device)
        m = min(self.modes, xf.shape[-1])
        out[..., :m] = torch.einsum("bix,iox->box", xf[..., :m], self.w[..., :m])
        return torch.fft.irfft(out, n=x.shape[-1])


class FNO1d(nn.Module):
    """Lift -> L x (spectral conv + pointwise linear, GELU) -> project.
    Input channels: u0(x) and the coordinate x, so the model sees where it is.
    With residual=True the network predicts the increment u(t+dt) - u(t), like the CNN baseline."""

    def __init__(self, modes=16, width=32, layers=4, residual=True):
        super().__init__()
        self.residual = residual
        self.lift = nn.Conv1d(2, width, 1)
        self.spec = nn.ModuleList(SpectralConv1d(width, width, modes) for _ in range(layers))
        self.point = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in range(layers))
        self.proj = nn.Sequential(nn.Conv1d(width, 128, 1), nn.GELU(), nn.Conv1d(128, 1, 1))

    def forward(self, u):  # u: (batch, n)
        n = u.shape[-1]
        x = torch.linspace(0, 1, n + 1, device=u.device)[:-1].expand(u.shape[0], n)
        h = self.lift(torch.stack([u, x], dim=1))
        for i, (s, p) in enumerate(zip(self.spec, self.point)):
            h = s(h) + p(h)
            if i < len(self.spec) - 1:
                h = nn.functional.gelu(h)
        out = self.proj(h)[:, 0]
        return out + u if self.residual else out


class CNN1d(nn.Module):
    """Baseline with local kernels of fixed size in grid points (circular padding).
    Predicts the increment u(t+dt) - u(t) (residual connection)."""

    def __init__(self, width=48, layers=6, kernel=9):
        super().__init__()
        mods, c = [], 1
        for _ in range(layers):
            mods += [nn.Conv1d(c, width, kernel, padding=kernel // 2, padding_mode="circular"), nn.GELU()]
            c = width
        mods += [nn.Conv1d(width, 1, 1)]
        self.net = nn.Sequential(*mods)

    def forward(self, u):
        return self.net(u[:, None])[:, 0] + u


def n_params(model):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
