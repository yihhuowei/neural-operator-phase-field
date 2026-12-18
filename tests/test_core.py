import numpy as np
import torch

from nopf.models import FNO1d, SpectralConv1d
from nopf.solver import allen_cahn, grf


def test_constant_states():
    u = np.ones((1, 32))
    assert np.allclose(allen_cahn(u, 0.05), 1.0)
    assert np.allclose(allen_cahn(-u, 0.05), -1.0)
    small = 1e-3 * np.ones((1, 32))
    # u_t = u - u^3 ~ u for small u: exponential growth with rate 1
    assert np.isclose(allen_cahn(small, 0.5, dt=1e-4)[0, 0], 1e-3 * np.exp(0.5), rtol=1e-3)


def test_solver_converges_in_time_step():
    rng = np.random.default_rng(0)
    u0 = grf(2, 128, 0.08, rng)
    a = allen_cahn(u0, 0.1, dt=2e-4)
    b = allen_cahn(u0, 0.1, dt=1e-4)
    c = allen_cahn(u0, 0.1, dt=5e-5)
    e1, e2 = np.abs(a - c).max(), np.abs(b - c).max()
    assert e2 < e1 and e1 / e2 > 2.5  # first-order in time


def test_spectral_layer_is_resolution_consistent():
    torch.manual_seed(0)
    layer = SpectralConv1d(1, 1, 4)
    x = torch.linspace(0, 1, 257)[:-1]
    f = torch.sin(2 * np.pi * x) + 0.5 * torch.cos(4 * np.pi * x)
    out_fine = layer(f[None, None])[0, 0]
    out_coarse = layer(f[::4][None, None])[0, 0]
    # irfft normalisation makes band-limited outputs agree on the shared grid points
    assert torch.allclose(out_fine[::4], out_coarse, atol=1e-5)


def test_fno_shapes():
    m = FNO1d(modes=8, width=8, layers=2)
    for n in [32, 64, 128]:
        assert m(torch.zeros(3, n)).shape == (3, n)


def test_spectral_layer_aliasing_on_coarse_grid():
    layer = SpectralConv1d(1, 1, 4)
    with torch.no_grad():
        layer.w.fill_(1)  # Keep modes 0 through 3 with unit gain.
    x = torch.arange(256, dtype=torch.float64) / 256
    for k in (2, 20, 40, 60, 62, 63):
        f = torch.sin(2 * np.pi * k * x).float()[None, None]
        fine = layer(f)[..., ::4]
        coarse = layer(f[..., ::4])
        if k in (62, 63):  # Fold to -2 and -1, inside the passband.
            assert not torch.allclose(fine, coarse, atol=1e-5), k
            assert torch.allclose(coarse, f[..., ::4], atol=1e-5), k
        else:
            assert torch.allclose(fine, coarse, atol=1e-5), k
