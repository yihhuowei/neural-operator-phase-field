"""Measure the fraction of field energy above the 64-point Nyquist frequency."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nopf.solver import allen_cahn, grf


def tail_fraction(u):
    n = u.shape[-1]
    k = np.fft.fftfreq(n, d=1 / n)
    energy = np.abs(np.fft.fft(u, axis=-1)) ** 2
    return energy[..., np.abs(k) > 32].sum() / energy.sum()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("length scale   t=0          t=0.05   (energy fraction for |k| > 32)")
    for ell in (0.06, 0.03):
        u = grf(100, 256, ell, rng)
        v = allen_cahn(u, 0.05)
        print(f"{ell:12.2f}   {tail_fraction(u):.4e}   {tail_fraction(v):.4e}")
