# Why Diffusion Models Don't Memorize from Scratch in PyTorch

Why Diffusion Models Don't Memorize (Bonnaire, Urfin, Biroli and Mezard, 2025), rebuilt in PyTorch at CPU scale on the paper's own synthetic experiment: a two-Gaussian mixture in 8 dimensions and a small residual network that predicts the injected noise. Write the noise schedule and its map to the paper's diffusion time t, the exact denoiser of the mixture, the empirical denoiser of a finite training set (the global minimum of the training loss, which only reproduces training points), and the sampler that integrates the backward equation. Write the paper's measurements: the memorised fraction from the nearest and second-nearest training points, a Frechet distance to fresh data, and the training and test loss at one noise level. Then train the same network on 16 to 128 points and read two training times off the curves: tau_gen, when samples become good, and tau_mem, when they start to copy the training set. The last part rebuilds the paper's theory: a random-features score model whose gradient flow you solve in closed form, with the predicted memorisation time printed next to the measured one. Every place where the small run differs from the paper is stated in the output.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** noise_schedule
- [x] **2.** gmm_denoiser
- [x] **3.** empirical_denoiser
- [x] **4.** sde_sample
- [x] **5.** memorized_fraction
- [x] **6.** frechet_distance
- [x] **7.** denoising_loss
- [x] **8.** Denoiser
- [x] **9.** train_denoiser
- [x] **10.** find_timescales
- [x] **11.** rf_matrices
- [x] **12.** rf_loss
- [x] **13.** rf_gradient_flow
- [x] **14.** rf_tau_mem

---

Built on Deep-ML.
