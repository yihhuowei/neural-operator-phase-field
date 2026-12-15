"""Reference solver and random initial conditions for the 1D Allen-Cahn equation

    u_t = eps^2 u_xx + u - u^3,   x in [0, 1) periodic.

Semi-implicit Fourier spectral scheme: diffusion implicit, reaction explicit,
    u_hat^{n+1} = (u_hat^n + dt * FFT[u^n - (u^n)^3]) / (1 + dt eps^2 k^2).
"""
import numpy as np


def grf(n_samples, n_grid, length_scale, rng, amplitude=0.6):
    """Periodic Gaussian random fields with a squared-exponential spectrum."""
    k = np.fft.fftfreq(n_grid, d=1.0 / n_grid)
    spec = np.exp(-0.5 * (2 * np.pi * k * length_scale) ** 2)
    spec[0] = 0.0
    z = rng.standard_normal((n_samples, n_grid)) + 1j * rng.standard_normal((n_samples, n_grid))
    f = np.real(np.fft.ifft(z * np.sqrt(spec), axis=-1))
    return amplitude * f / f.std(axis=-1, keepdims=True)


def allen_cahn(u0, t_end, eps=0.03, dt=1e-4):
    """Integrate a batch of initial conditions (n_samples, n_grid) to time t_end."""
    n = u0.shape[-1]
    k = 2 * np.pi * np.fft.fftfreq(n, d=1.0 / n)
    denom = 1 + dt * eps**2 * k**2
    u = u0.copy()
    for _ in range(int(round(t_end / dt))):
        u = np.real(np.fft.ifft((np.fft.fft(u, axis=-1) + dt * np.fft.fft(u - u**3, axis=-1)) / denom, axis=-1))
    return u


def downsample(u, factor):
    """Restrict a fine-grid field to every `factor`-th point (the fields are smooth)."""
    return u[..., ::factor]
