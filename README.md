# Fourier neural operator vs. CNN for phase-field dynamics: what transfers across resolutions

> **AI-assisted self-study reproduction.** Most of the code, figures and text here were written by AI coding assistants (Claude and Codex) as a learning exercise. It reproduces published results on a small scale and is not independent research.

Neural operators (Li et al., ICLR 2021; Kovachki et al., JMLR 2023) are meant to learn maps between *functions* rather than between fixed-size arrays. The practical claim is that a model trained on one grid can be evaluated on another. This repository tests that claim, and its limits, on the 1D Allen–Cahn equation, a minimal phase-field model of phase separation:

$$u_t=\varepsilon^2u_{xx}+u-u^3,\qquad x\in[0,1)\ \text{periodic},\quad \varepsilon=0.03 .$$

Both models learn the **solution operator over one time step** $u(t)\mapsto u(t+0.05)$ from pairs computed by a semi-implicit Fourier spectral solver:

* **FNO:** lift → 4 spectral layers (16 Fourier modes, width 32) → project; 139,745 real parameters.
* **CNN baseline:** 6 circular convolutions (kernel 9, width 48); 104,449 parameters.

Both predict the *increment* $u(t+0.05)-u(t)$ (a residual connection). Both are trained the same way: the same 3,000 pairs on a **64-point grid**, Adam with a cosine schedule for 250 epochs, and a relative-L2 loss. Initial conditions are periodic Gaussian random fields with length scale 0.06. Pairs cover $t\in[0,0.25]$.

## Results

![results](figures/results.png)

Relative L2 error on 100 unseen test trajectories. Every number is from [`results/summary.json`](results/summary.json).

| | 64 points (training grid) | 128 points | 256 points | finer initial features (ℓ = 0.03), 64 points |
|---|---|---|---|---|
| FNO | 5.5e-4 | **5.5e-4** | **5.5e-4** | 2.5e-2 |
| CNN | **1.1e-4** | 1.8e-2 | 2.3e-2 | **6.2e-3** |
| predict no change | 3.4e-2 | | | |

What this shows:

* **On the grid it was trained on, the CNN is about 5× more accurate.** Being a neural operator does not make a model more accurate per se.
* **On other grids the FNO's error does not change at all** (5.46e-4, 5.47e-4, 5.48e-4), while the CNN's grows about 200× and approaches the trivial "predict no change" baseline. The CNN's kernels are 9 *grid points* wide. On a finer grid they cover a smaller physical neighbourhood, so the learned stencil for $\varepsilon^2u_{xx}$ becomes the wrong operator. The FNO's spectral weights are attached to physical wavenumbers, and the same weights apply on any grid.
* **The FNO is worse on inputs with finer features than it was trained on** (2.5e-2 vs 6.2e-3 for the CNN). Resolution invariance is not the same thing as generalisation to a new input distribution. Why the FNO degrades more here is not yet pinned down. One hypothesis to test: global Fourier weights may fit the training spectrum more tightly than a local stencil does.
  * [Energy above the 64-point Nyquist frequency](experiments/aliasing.py) ($|k|>32$, pooled over 100 fields on 256 points, seed 0, $t=0$ → $0.05$)
    * $\ell=0.06$ — $4.44\times10^{-32}$ → $1.52\times10^{-12}$
    * $\ell=0.03$ — $9.25\times10^{-10}$ → $7.07\times10^{-8}$
* **The residual connection matters for the FNO.** An earlier run with the FNO predicting $u(t+0.05)$ directly (`FNO1d(residual=False)`) had twice the one-step error (1.1e-3). Its error also grew with resolution (1.8e-3 at 128 points, 2.4e-3 at 256). The likely reason is that, without the skip connection, the network has to reproduce all of $u$, including modes above the 16-mode cutoff, through its pointwise layers alone. The fair comparison gives both models the same skip connection.
* **Rollouts** (right panel): applying the learned step 10 times, to $t=0.5$, twice past the training horizon, gives final errors of 1.7e-3 (FNO) and 3.8e-4 (CNN). The FNO's error grows faster once it leaves the training time range.
* **Speed:** on a laptop CPU, the FNO evaluates 100 samples on 256 points in 0.11 s, against 0.34 s for the reference solver. That is a modest 3× gain, because this solver is already cheap. Speed-ups matter for stiff 2D/3D problems, not for this one.

## Code

```
nopf/solver.py          semi-implicit Fourier spectral Allen–Cahn solver, Gaussian random fields
nopf/models.py          FNO1d (spectral convolution in plain PyTorch) and CNN1d baseline
experiments/run_all.py  data generation, training, training metrics and the figure
tests/test_core.py      solver fixed points and growth rate, first-order convergence in dt,
                        spectral grid consistency and aliasing, FNO shapes on any grid
```

```bash
pip install -r requirements.txt
python -m pytest -q
python experiments/aliasing.py
python experiments/run_all.py   # ~4 min on an Apple-silicon GPU (MPS), ~40 min on CPU
```

The training script uses MPS or CUDA when available. Results differ between devices in the last digits. The numbers above come from an M-series GPU.

## Next steps

* 2D Allen–Cahn or Cahn–Hilliard (conserved dynamics) on 64² → 256² grids, where a solver is genuinely expensive.
* Train on a mix of resolutions and on a wider range of initial length scales, to separate the two failure modes above.
* Add physics-informed loss terms, such as the free-energy decrease $\frac{d}{dt}\int(\tfrac{\varepsilon^2}{2}u_x^2+\tfrac14(1-u^2)^2)\,dx\le0$, and check whether they improve long rollouts.

## References

1. Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, A. Anandkumar, *Fourier neural operator for parametric partial differential equations*, ICLR (2021).
2. N. Kovachki et al., *Neural operator: learning maps between function spaces with applications to PDEs*, JMLR 24 (2023).
3. S. M. Allen, J. W. Cahn, *A microscopic theory for antiphase boundary motion and its application to antiphase domain coarsening*, Acta Metall. 27, 1085 (1979).
