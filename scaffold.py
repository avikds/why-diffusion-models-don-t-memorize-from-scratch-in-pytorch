"""
Why Diffusion Models Don't Memorize from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Why Diffusion Models Don't Memorize from Scratch in PyTorch (Bonnaire, Urfin, Biroli and Mezard, 2025).

Story: on the paper's two-Gaussian mixture in 8 dimensions, sample with the exact denoiser (new points)
and with the empirical denoiser of a training set (only copies). Then train the paper's 102,024-parameter
residual network on n = 16, 32, 64 and 128 points, measuring at 14 training times the Frechet distance
of 500 samples to fresh data, the memorised fraction, and the training and test loss at t = 0.01. Read
tau_gen and tau_mem off each run. Last, the random-features model: solve its gradient flow in closed
form for four training-set sizes and print the measured overfitting time next to the paper's
psi_p / (Delta_t lambda_min). The paper trains for up to millions of SGD steps on n from 128 to 4096
(and U-Nets on up to 32,768 face images); these runs take a few thousand Adam steps on at most 128
points, so the numbers show the direction of the paper's result and not its exact scaling law.
"""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_gmm(n, d=8, seed=0):
    """n points from the paper's two-Gaussian mixture in d dimensions, as an (n, d) float32 tensor.

    Half of the mass is a unit-covariance Gaussian centred on mu = (1, ..., 1) and half is one centred on -mu.
    Each point picks its sign with a fair coin and adds standard Gaussian noise; the draw depends only on seed."""
    g = torch.Generator().manual_seed(seed)
    sign = torch.randint(0, 2, (n, 1), generator=g).double() * 2 - 1
    return (sign * torch.ones(d, dtype=torch.float64) + torch.randn(n, d, generator=g, dtype=torch.float64)).float()


D, WIDTH = 8, 128                       # the paper's mixture dimension and network width: p = 102,024
RUNS = [(16, 2500), (32, 5000), (64, 10000), (128, 16000)]      # (n, number of Adam updates)
BATCH, LR = 32, 1e-3
N_SAMPLES, N_SDE, N_TEST = 500, 50, 2000
K_LOSS = 39                             # the schedule step closest to t = 0.01, where the paper reports its losses
N_CHECK = 14
RF_D, RF_PSI_P, RF_T, RF_NOISE = 20, 64, 0.1, 100
RF_PSI_N = [2, 4, 8, 16]


def section(title, t0):
    print(f"\n{title}   [{time.time() - t0:.0f}s]")


def fmt(v, spec):
    return "   none" if v is None else format(v, spec)


def run_mixture(n, n_steps, alpha_bar, test, t0):
    train = make_gmm(n, d=D, seed=100)
    torch.manual_seed(0)
    model = Denoiser(D, WIDTH)
    g_eval = torch.Generator().manual_seed(5)
    start = torch.randn(N_SAMPLES, D, generator=g_eval)
    xi_train = torch.randn(max(1, 2000 // n), n, D, generator=g_eval)
    xi_test = torch.randn(1, N_TEST, D, generator=g_eval)

    def measure(m):
        samples = sde_sample(m, start, alpha_bar, N_SDE, g_eval)
        return {"fd": frechet_distance(samples, test), "f_mem": memorized_fraction(samples, train),
                "L_train": denoising_loss(m, train, alpha_bar, K_LOSS, xi_train),
                "L_test": denoising_loss(m, test, alpha_bar, K_LOSS, xi_test)}

    marks = sorted({int(round(s)) for s in np.geomspace(100, n_steps, N_CHECK)})
    rec = train_denoiser(model, train, alpha_bar, n_steps, BATCH, LR, torch.Generator().manual_seed(1000),
                         eval_at=marks, evaluate=measure)
    print(f"\n    n = {n}: {n_steps:,} Adam updates, batch {min(BATCH, n)}   [{time.time() - t0:.0f}s]")
    print("        tau    Frechet   f_mem   L_train   L_test   L_gen")
    for r in rec:
        print(f"    {r['step']:7,d}   {r['fd']:8.3f}   {r['f_mem']:5.3f}   {r['L_train']:7.3f}   {r['L_test']:6.3f}   "
              f"{r['L_test'] - r['L_train']:5.2f}")
    emp = lambda x, k: empirical_denoiser(x, alpha_bar[k][:, None], train)
    copies = sde_sample(emp, start, alpha_bar, N_SDE, g_eval)
    ref = {"fd": frechet_distance(copies, test), "f_mem": memorized_fraction(copies, train),
           "L_train": denoising_loss(emp, train, alpha_bar, K_LOSS, xi_train),
           "L_test": denoising_loss(emp, test, alpha_bar, K_LOSS, xi_test)}
    print(f"    empirical   {ref['fd']:8.3f}   {ref['f_mem']:5.3f}   {ref['L_train']:7.3f}   {ref['L_test']:6.3f}   "
          f"{ref['L_test'] - ref['L_train']:5.2f}   <- where training is heading")
    return rec


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    alpha_bar, t = noise_schedule()
    mu = torch.ones(D)
    test = make_gmm(N_TEST, d=D, seed=7)

    # ---- 1. The setting ----
    section("[1] The setting: the paper's Gaussian mixture, 0.5 N(mu, I) + 0.5 N(-mu, I) with mu = (1, ..., 1), d = 8", t0)
    print(f"    schedule: T = 1000, beta from 1e-4 to 2e-2; diffusion time t = -0.5 log(alpha_bar) runs from "
          f"{float(t[1]):.1e} (step 1) to {float(t[1000]):.2f} (step 1000)")
    print(f"    losses are reported at step {K_LOSS}, t = {float(t[K_LOSS]):.4f} (the paper: t = 0.01)")
    model = Denoiser(D, WIDTH)
    p = sum(q.numel() for q in model.parameters())
    print(f"    network: 3 residual blocks of width W = {WIDTH}, p = {p:,} parameters "
          f"(the paper's formula W(2d + 13) + d + 6W^2 = {WIDTH * (2 * D + 13) + D + 6 * WIDTH ** 2:,})")

    # ---- 2. The two reference denoisers ----
    section(f"[2] Two denoisers that need no training, sampled with {N_SDE} Euler-Maruyama steps ({N_SAMPLES} samples)", t0)
    g = torch.Generator().manual_seed(5)
    start = torch.randn(N_SAMPLES, D, generator=g)
    pop = lambda x, k: gmm_denoiser(x, alpha_bar[k][:, None], mu)
    fresh = sde_sample(pop, start, alpha_bar, N_SDE, g)
    print("    f_mem = fraction of samples whose nearest training point is more than 3 times closer than the second nearest")
    print("    Frechet = Frechet distance between Gaussians fitted to the samples and to 2,000 fresh points (raw coordinates)")
    print("    denoiser                   n    Frechet   f_mem")
    for n, _ in RUNS:
        train = make_gmm(n, d=D, seed=100)
        emp = lambda x, k: empirical_denoiser(x, alpha_bar[k][:, None], train)
        copies = sde_sample(emp, start, alpha_bar, N_SDE, g)
        print(f"    exact score of the mixture {n:4d}   {frechet_distance(fresh, test):7.3f}   {memorized_fraction(fresh, train):5.3f}")
        print(f"    empirical score of n points{n:4d}   {frechet_distance(copies, test):7.3f}   {memorized_fraction(copies, train):5.3f}")
    print("    the exact score makes new points (f_mem 0); the empirical score, the global minimum of the training loss,")
    print("    returns training points only (f_mem 1), and its samples are worse the smaller n is")

    # ---- 3. Training runs ----
    section(f"[3] Training the network on n points: Adam, lr {LR:g}, batch min(n, {BATCH}), measured at {N_CHECK} training times", t0)
    print("    L_train, L_test: the denoising loss at t = 0.01 on the n training points and on 2,000 test points;"
          " L_gen = L_test - L_train")
    records = {}
    for n, n_steps in RUNS:
        records[n] = run_mixture(n, n_steps, alpha_bar, test, t0)

    # ---- 4. The two timescales ----
    section("[4] The two timescales (tau in Adam updates)", t0)
    print("    tau_gen: first checkpoint with Frechet <= 3 x the best of the run.  tau_mem: f_mem crosses 5% (interpolated).")
    print("    tau_split: first checkpoint where L_gen is 1 above its first value.  All three rules are ours; the paper reads its times off plots.")
    print("       n   tau_gen   tau_mem   tau_mem/n   tau_mem/tau_gen   tau_split   f_mem at tau_gen   f_mem at the end")
    rows = []
    for n, _ in RUNS:
        rec = records[n]
        steps = [r["step"] for r in rec]
        ts = find_timescales(steps, [r["fd"] for r in rec], [r["f_mem"] for r in rec])
        gap0 = rec[0]["L_test"] - rec[0]["L_train"]
        split = next((r["step"] for r in rec if r["L_test"] - r["L_train"] > gap0 + 1.0), None)
        at_gen = next(r["f_mem"] for r in rec if r["step"] == ts["tau_gen"])
        rows.append((n, ts))
        print(f"    {n:4d}   {ts['tau_gen']:7,d}   {fmt(ts['tau_mem'], '7,.0f')}   "
              f"{fmt(None if ts['tau_mem'] is None else ts['tau_mem'] / n, '9.1f')}   {fmt(ts['window'], '15.1f')}   "
              f"{fmt(split, '9,d')}   {at_gen:16.3f}   {rec[-1]['f_mem']:16.3f}")
    known = [(n, ts) for n, ts in rows if ts["tau_mem"] is not None]
    if len(known) >= 2:
        slope = np.polyfit(np.log([n for n, _ in known]), np.log([ts["tau_mem"] for _, ts in known]), 1)[0]
        gens = [ts["tau_gen"] for _, ts in rows]
        print(f"    tau_mem grows as n^{slope:.2f} over these runs (the paper: proportional to n, exponent 1);"
              f" tau_gen stays between {min(gens):,} and {max(gens):,}")
    print("    the paper (same mixture, same network, SGD with momentum, full batch, n = 256 to 4,096, up to 4M updates):")
    print("    quality reaches its best at a tau_gen that does not depend on n, and f_mem rises at tau_mem proportional to n")

    # ---- 5. Random features ----
    p_rf = RF_PSI_P * RF_D
    delta = 1 - math.exp(-2 * RF_T)
    section(f"[5] Random features: s_A(x) = A tanh(W x / sqrt(d)) / sqrt(p), d = {RF_D}, p = {p_rf} (psi_p = {RF_PSI_P}),"
            f" t = {RF_T}, Gaussian data", t0)
    print("    gradient flow from A = 0 solved in closed form; U, V from 100 noise draws per point; test loss on 2,000 new points")
    g = torch.Generator().manual_seed(0)
    W = torch.randn(p_rf, RF_D, generator=g, dtype=torch.float64)
    x_test = torch.randn(2000, RF_D, generator=g, dtype=torch.float64)
    U_te, V_te = rf_matrices(W, x_test, RF_T, torch.randn(25, 2000, RF_D, generator=g, dtype=torch.float64))
    taus = np.geomspace(1e-2, 1e6, 97)
    print("    tau_gen: test loss has made half of its fall.  tau_mem (measured): L_gen reaches half of its final value.")
    print("    psi_n     n   tau_gen   tau_mem measured   paper psi_p/(Delta_t lambda_min)   ratio   best L_test   final L_train   final L_test")
    measured = []
    for psi_n in RF_PSI_N:
        n = psi_n * RF_D
        x = torch.randn(n, RF_D, generator=g, dtype=torch.float64)
        U, V = rf_matrices(W, x, RF_T, torch.randn(RF_NOISE, n, RF_D, generator=g, dtype=torch.float64))
        path = rf_gradient_flow(U, V, [float(tau) for tau in taus], RF_T, RF_D)
        l_train = np.array([rf_loss(A, U, V, RF_T) for A in path])
        l_test = np.array([rf_loss(A, U_te, V_te, RF_T) for A in path])
        gap = l_test - l_train
        tau_gen = taus[int(np.argmax(l_test <= 1 - 0.5 * (1 - l_test.min())))]
        tau_mem = taus[int(np.argmax(gap >= 0.5 * gap[-1]))]
        pred = rf_tau_mem(RF_T, RF_PSI_P, psi_n)["tau_mem"]
        measured.append(tau_mem)
        print(f"    {psi_n:5d}  {n:4d}   {tau_gen:7.2f}   {tau_mem:16,.0f}   {pred:32,.0f}   {tau_mem / pred:5.2f}   "
              f"{l_test.min():11.3f}   {l_train[-1]:13.3f}   {l_test[-1]:12.3f}")
    slope = np.polyfit(np.log(RF_PSI_N), np.log(measured), 1)[0]
    print(f"    measured tau_mem grows as n^{slope:.2f}; tau_gen does not move; more data also lowers the final test loss")
    print("    the paper (d = 100, psi_n = 4 to 32): the loss curves fall on one curve when tau is divided by its tau_mem")

    # ---- 6. Honest notes ----
    section("[6] What this small run does and does not show", t0)
    print("    - Same mixture, dimension, network and parameter count as the paper's synthetic experiment. Different: Adam at lr 1e-3")
    print("      with batch 32 (the paper: SGD with momentum 0.95, lr 6e-3, full batch; it reports that Adam gives the same picture")
    print("      in far fewer steps), n = 16 to 128 (the paper: 128 to 4,096), 500 samples and 50 sampler steps (10,000 and 1,000).")
    print("    - Quality is a Frechet distance on raw coordinates. The paper uses FID on images and a KL divergence on this")
    print("      mixture. The distance fluctuates between checkpoints, with occasional spikes; that is the small model, not the data.")
    print("    - One seed per n and thresholds chosen by us. The growth of tau_mem with n is clear; its exponent is not measured")
    print("      precisely here and need not come out as the paper's 1. Do not read tau_mem/n as a constant of the method.")
    print("    - tau_gen does not follow n the way tau_mem does, but it is not constant here either: the rule is relative to each")
    print("      run's best distance, and one seed per n is noisy. The paper's curves, with 10,000 samples, are far smoother.")
    print("    - At the smallest n the window between tau_gen and tau_mem is narrow or absent: the paper's n_gm, the size below")
    print("      which memorisation starts before quality has converged.")
    print("    - Random features: measured and predicted times agree only within a factor of about 2, and the measured one grows")
    print("      more slowly than n. The prediction is for d to infinity and psi_p >> psi_n >> 1 (the paper's numerics: d = 100);")
    print("      d = 20 with psi_n up to 16 at psi_p = 64 is far from both. The paper's formula also drops a factor 2.")
    print("    - Not rebuilt: the U-Net runs on CelebA faces, the width study (tau_gen ~ 1/W, tau_mem ~ n/W), the (n, p) phase")
    print("      diagram, and the regime n > n*(p) where memorisation never comes.")
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

