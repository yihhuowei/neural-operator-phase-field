"""Regenerate every figure and number in the README (~4 min with an Apple-silicon GPU, ~40 min on CPU)."""
import copy
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nopf.models import CNN1d, FNO1d, n_params
from nopf.solver import allen_cahn, downsample, grf

torch.manual_seed(0)
# Apple-silicon GPU or CUDA if present (training is ~10x faster); results differ slightly
# between devices in the last digits, the README numbers come from an M-series GPU.
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
FINE, TRAIN_N = 256, 64
EPS, STEP = 0.03, 0.05  # one learned step advances time by 0.05
T0 = time.time()
OUT = {"eps": EPS, "step": STEP, "fine_grid": FINE, "train_grid": TRAIN_N}


def trajectories(n_traj, n_steps, ls, rng):
    u = grf(n_traj, FINE, ls, rng)
    traj = [u]
    for _ in range(n_steps):
        u = allen_cahn(u, STEP, eps=EPS)
        traj.append(u)
    return np.stack(traj, axis=1)  # (n_traj, n_steps + 1, FINE)


def rel_l2(pred, true):
    return float(np.mean(np.linalg.norm(pred - true, axis=-1) / np.linalg.norm(true, axis=-1)))


def train(model, X, Y, epochs=250, batch=64, lr=2e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X = torch.tensor(X, dtype=torch.float32, device=DEV)
    Y = torch.tensor(Y, dtype=torch.float32, device=DEV)
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=DEV)
        tot = 0.0
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            pred = model(X[idx])
            loss = (torch.linalg.norm(pred - Y[idx], dim=-1) / torch.linalg.norm(Y[idx], dim=-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        hist.append(tot / len(X))
    return hist


@torch.no_grad()
def apply(model, U):
    return model(torch.tensor(U, dtype=torch.float32, device=DEV)).cpu().numpy().astype(float)


def main():
    rng = np.random.default_rng(2026)
    tr = trajectories(600, 5, 0.06, rng)       # pairs (t, t + STEP) for t = 0 .. 0.20
    te = trajectories(100, 10, 0.06, rng)      # test: same distribution, rolled out to t = 0.5
    ood = trajectories(100, 1, 0.03, rng)      # out of distribution: finer initial features
    print("data", f"{time.time() - T0:.0f}s")
    X = downsample(tr[:, :-1].reshape(-1, FINE), FINE // TRAIN_N)
    Y = downsample(tr[:, 1:].reshape(-1, FINE), FINE // TRAIN_N)
    models = {"FNO": FNO1d(modes=16, width=32, layers=4).to(DEV), "CNN": CNN1d(width=48, layers=6, kernel=9).to(DEV)}
    OUT["device"] = DEV.type
    OUT["params"] = {k: n_params(m) for k, m in models.items()}
    OUT["n_train_pairs"] = len(X)
    hist = {}
    for name, m in models.items():
        t = time.time()
        hist[name] = train(m, X, Y)
        OUT.setdefault("train_time_s", {})[name] = round(time.time() - t, 1)
        print("trained", name, hist[name][-1], f"{time.time() - T0:.0f}s")

    res = {}
    for name, m in models.items():
        r = {}
        for n in [64, 128, 256]:
            f = FINE // n
            r[f"one_step_rel_l2_grid{n}"] = rel_l2(apply(m, downsample(te[:, 0], f)), downsample(te[:, 1], f))
        r["ood_one_step_rel_l2_grid64"] = rel_l2(apply(m, downsample(ood[:, 0], 4)), downsample(ood[:, 1], 4))
        u = downsample(te[:, 0], 4)
        roll = []
        for k in range(1, 11):
            u = apply(m, u)
            roll.append(rel_l2(u, downsample(te[:, k], 4)))
        r["rollout_rel_l2_grid64"] = roll
        res[name] = r
    baseline_identity = rel_l2(downsample(te[:, 0], 4), downsample(te[:, 1], 4))
    OUT["results"] = res
    OUT["identity_baseline_one_step"] = baseline_identity

    # timing: solver at the fine grid vs FNO evaluated at the fine grid
    u0 = te[:, 0]
    t = time.time()
    allen_cahn(u0, STEP, eps=EPS)
    t_solver = time.time() - t
    fno_cpu = copy.deepcopy(models["FNO"]).cpu()  # time both on the CPU for a fair comparison
    with torch.no_grad():
        u0_t = torch.tensor(u0, dtype=torch.float32)
        fno_cpu(u0_t)  # warm-up
        t = time.time()
        fno_cpu(u0_t)
        t_fno = time.time() - t
    OUT["timing_100_samples_grid256_cpu_s"] = {"spectral_solver": round(t_solver, 3), "FNO": round(t_fno, 4)}
    OUT["runtime_s"] = round(time.time() - T0, 1)
    (ROOT / "results" / "summary.json").write_text(json.dumps(OUT, indent=2))
    print(json.dumps(OUT, indent=1))

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    x = np.linspace(0, 1, FINE, endpoint=False)
    j = 3
    u = te[j:j + 1, 0]
    ax[0].plot(x, te[j, 0], color="gray", lw=1, label="t = 0")
    for k, c in [(2, "C0"), (6, "C1"), (10, "C2")]:
        ax[0].plot(x, te[j, k], color=c, lw=2, label=f"solver, t = {k * STEP:.2f}")
    um = downsample(te[j:j + 1, 0], 4)
    for k in range(1, 11):
        um = apply(models["FNO"], um)
        if k in (2, 6, 10):
            ax[0].plot(x[::4], um[0], "o", ms=3, color={2: "C0", 6: "C1", 10: "C2"}[k])
    ax[0].set(xlabel="x", ylabel="u", title="Allen–Cahn: solver (lines) vs FNO rollout on 64 points (dots)")
    ax[0].legend(fontsize=7, loc="lower right")
    grids = [64, 128, 256]
    w = 0.35
    for i, (name, c) in enumerate([("FNO", "C0"), ("CNN", "C3")]):
        ax[1].bar(np.arange(3) + (i - 0.5) * w, [res[name][f"one_step_rel_l2_grid{n}"] for n in grids], w, color=c, label=name)
    ax[1].axhline(baseline_identity, color="gray", ls="--", lw=1, label="predict no change")
    ax[1].set(xticks=range(3), xticklabels=[f"{n} points" for n in grids], yscale="log", ylabel="relative L2 error",
              title="One step; trained on 64 points only")
    ax[1].legend(fontsize=8)
    for name, c in [("FNO", "C0"), ("CNN", "C3")]:
        ax[2].plot(np.arange(1, 11) * STEP, res[name]["rollout_rel_l2_grid64"], "o-", color=c, label=name)
    ax[2].set(xlabel="time t (autoregressive steps of 0.05)", ylabel="relative L2 error", yscale="log",
              title="Error growth when the learned step is applied repeatedly")
    ax[2].axvline(0.25, color="gray", ls=":", lw=1)
    ax[2].text(0.26, ax[2].get_ylim()[0] * 1.5, "beyond training times", fontsize=8, color="gray")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "results.png", dpi=150)


if __name__ == "__main__":
    main()
