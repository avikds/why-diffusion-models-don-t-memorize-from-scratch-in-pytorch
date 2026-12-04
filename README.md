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

## Results

```
[1] The setting: the paper's Gaussian mixture, 0.5 N(mu, I) + 0.5 N(-mu, I) with mu = (1, ..., 1), d = 8   [0s]
    schedule: T = 1000, beta from 1e-4 to 2e-2; diffusion time t = -0.5 log(alpha_bar) runs from 5.0e-05 (step 1) to 5.06 (step 1000)
    losses are reported at step 39, t = 0.0093 (the paper: t = 0.01)
    network: 3 residual blocks of width W = 128, p = 102,024 parameters (the paper's formula W(2d + 13) + d + 6W^2 = 102,024)

[2] Two denoisers that need no training, sampled with 50 Euler-Maruyama steps (500 samples)   [0s]
    f_mem = fraction of samples whose nearest training point is more than 3 times closer than the second nearest
    Frechet = Frechet distance between Gaussians fitted to the samples and to 2,000 fresh points (raw coordinates)
    denoiser                   n    Frechet   f_mem
    exact score of the mixture   16     0.077   0.000
    empirical score of n points  16     3.692   1.000
    exact score of the mixture   32     0.077   0.000
    empirical score of n points  32     1.545   1.000
    exact score of the mixture   64     0.077   0.000
    empirical score of n points  64     0.498   1.000
    exact score of the mixture  128     0.077   0.000
    empirical score of n points 128     0.345   1.000
    the exact score makes new points (f_mem 0); the empirical score, the global minimum of the training loss,
    returns training points only (f_mem 1), and its samples are worse the smaller n is

[3] Training the network on n points: Adam, lr 0.001, batch min(n, 32), measured at 14 training times   [1s]
    L_train, L_test: the denoising loss at t = 0.01 on the n training points and on 2,000 test points; L_gen = L_test - L_train

    n = 16: 2,500 Adam updates, batch 16   [10s]
        tau    Frechet   f_mem   L_train   L_test   L_gen
        100   1279.167   0.002     8.256    9.862    1.61
        128    181.689   0.000     8.417   10.176    1.76
        164     25.514   0.004     8.322   10.229    1.91
        210     14.455   0.004     7.982   10.028    2.05
        269     12.851   0.000     7.781    9.938    2.16
        345      4.514   0.006     7.746   10.146    2.40
        442      7.540   0.006     7.599   11.536    3.94
        566      3.539   0.018     7.206   11.540    4.33
        725      5.564   0.020     6.927   14.797    7.87
        929      4.032   0.082     6.401   16.885   10.48
      1,189      5.157   0.134     5.888   20.457   14.57
      1,524      5.332   0.190     5.296   23.865   18.57
      1,952      6.510   0.242     5.469   24.641   19.17
      2,500      4.508   0.486     3.579   27.223   23.64
    empirical      3.479   1.000     0.000   437.677   437.68   <- where training is heading

    n = 32: 5,000 Adam updates, batch 32   [33s]
        tau    Frechet   f_mem   L_train   L_test   L_gen
        100    213.338   0.000     8.630    9.500    0.87
        135     76.801   0.000     8.313    9.086    0.77
        183      4.898   0.000     8.301    8.994    0.69
        247      2.734   0.000     8.061    8.977    0.92
        333      2.035   0.002     8.014    9.016    1.00
        450      6.364   0.004     7.873    8.671    0.80
        608      3.617   0.000     7.751    8.891    1.14
        822      1.773   0.004     7.675    8.981    1.31
      1,111      1.390   0.002     7.532   10.147    2.62
      1,500      1.512   0.048     6.640   13.096    6.46
      2,027      3.848   0.084     5.906   17.737   11.83
      2,739      1.251   0.168     4.776   20.696   15.92
      3,701      2.088   0.320     3.856   24.002   20.15
      5,000      1.352   0.508     2.798   27.637   24.84
    empirical      1.343   1.000     0.000   321.192   321.19   <- where training is heading

    n = 64: 10,000 Adam updates, batch 32   [66s]
        tau    Frechet   f_mem   L_train   L_test   L_gen
        100    119.737   0.000     8.721    9.200    0.48
        143     23.330   0.000     8.384    8.803    0.42
        203     12.489   0.000     8.241    8.715    0.47
        289      0.804   0.000     7.972    8.373    0.40
        412      2.017   0.000     7.890    8.286    0.40
        588      0.671   0.000     7.861    8.205    0.34
        838      0.979   0.000     7.900    8.213    0.31
      1,194      0.744   0.002     7.804    8.224    0.42
      1,701      3.131   0.000     7.792    8.358    0.57
      2,424      1.783   0.002     7.576    9.180    1.60
      3,455      5.411   0.012     7.024   11.348    4.32
      4,924      0.801   0.068     6.008   14.256    8.25
      7,017      0.566   0.222     4.535   18.964   14.43
     10,000      0.927   0.352     3.406   23.733   20.33
    empirical      0.538   1.000     0.000   262.226   262.23   <- where training is heading

    n = 128: 16,000 Adam updates, batch 32   [103s]
        tau    Frechet   f_mem   L_train   L_test   L_gen
        100    196.927   0.000     8.581    8.809    0.23
        148      9.660   0.000     8.492    8.615    0.12
        218      1.460   0.000     8.168    8.339    0.17
        323      1.184   0.000     8.072    8.284    0.21
        477      2.212   0.000     7.938    8.165    0.23
        704      1.805   0.000     7.970    8.189    0.22
      1,041      0.995   0.000     7.910    8.148    0.24
      1,538      0.331   0.000     7.920    8.100    0.18
      2,272      1.997   0.004     7.910    8.183    0.27
      3,357      0.660   0.002     7.787    8.428    0.64
      4,960     22.401   0.000     7.503    9.029    1.53
      7,329      0.827   0.018     7.075   10.887    3.81
     10,829      1.060   0.028     6.120   14.161    8.04
     16,000      0.493   0.080     4.643   20.187   15.54
    empirical      0.361   1.000     0.000   223.158   223.16   <- where training is heading

[4] The two timescales (tau in Adam updates)   [104s]
    tau_gen: first checkpoint with Frechet <= 3 x the best of the run.  tau_mem: f_mem crosses 5% (interpolated).
    tau_split: first checkpoint where L_gen is 1 above its first value.  All three rules are ours; the paper reads its times off plots.
       n   tau_gen   tau_mem   tau_mem/n   tau_mem/tau_gen   tau_split   f_mem at tau_gen   f_mem at the end
      16       345       824        51.5               2.4         442              0.006              0.486
      32       247     1,529        47.8               6.2       1,111              0.000              0.508
      64       289     4,452        69.6              15.4       2,424              0.000              0.352
     128     1,538    13,017       101.7               8.5       4,960              0.000              0.080
    tau_mem grows as n^1.35 over these runs (the paper: proportional to n, exponent 1); tau_gen stays between 247 and 1,538
    the paper (same mixture, same network, SGD with momentum, full batch, n = 256 to 4,096, up to 4M updates):
    quality reaches its best at a tau_gen that does not depend on n, and f_mem rises at tau_mem proportional to n

[5] Random features: s_A(x) = A tanh(W x / sqrt(d)) / sqrt(p), d = 20, p = 1280 (psi_p = 64), t = 0.1, Gaussian data   [104s]
    gradient flow from A = 0 solved in closed form; U, V from 100 noise draws per point; test loss on 2,000 new points
    tau_gen: test loss has made half of its fall.  tau_mem (measured): L_gen reaches half of its final value.
    psi_n     n   tau_gen   tau_mem measured   paper psi_p/(Delta_t lambda_min)   ratio   best L_test   final L_train   final L_test
        2    40      2.61              2,154                              1,125    1.91         0.840           0.108          3.011
        4    80      2.61              4,642                              2,556    1.82         0.833           0.226          2.609
        8   160      2.61              8,254                              5,899    1.40         0.831           0.369          2.130
       16   320      2.61             10,000                             12,878    0.78         0.827           0.523          1.550
    measured tau_mem grows as n^0.75; tau_gen does not move; more data also lowers the final test loss
    the paper (d = 100, psi_n = 4 to 32): the loss curves fall on one curve when tau is divided by its tau_mem

[6] What this small run does and does not show   [202s]
    - Same mixture, dimension, network and parameter count as the paper's synthetic experiment. Different: Adam at lr 1e-3
      with batch 32 (the paper: SGD with momentum 0.95, lr 6e-3, full batch; it reports that Adam gives the same picture
      in far fewer steps), n = 16 to 128 (the paper: 128 to 4,096), 500 samples and 50 sampler steps (10,000 and 1,000).
    - Quality is a Frechet distance on raw coordinates. The paper uses FID on images and a KL divergence on this
      mixture. The distance fluctuates between checkpoints, with occasional spikes; that is the small model, not the data.
    - One seed per n and thresholds chosen by us. The growth of tau_mem with n is clear; its exponent is not measured
      precisely here and need not come out as the paper's 1. Do not read tau_mem/n as a constant of the method.
    - tau_gen does not follow n the way tau_mem does, but it is not constant here either: the rule is relative to each
      run's best distance, and one seed per n is noisy. The paper's curves, with 10,000 samples, are far smoother.
    - At the smallest n the window between tau_gen and tau_mem is narrow or absent: the paper's n_gm, the size below
      which memorisation starts before quality has converged.
    - Random features: measured and predicted times agree only within a factor of about 2, and the measured one grows
      more slowly than n. The prediction is for d to infinity and psi_p >> psi_n >> 1 (the paper's numerics: d = 100);
      d = 20 with psi_n up to 16 at psi_p = 64 is far from both. The paper's formula also drops a factor 2.
    - Not rebuilt: the U-Net runs on CelebA faces, the width study (tau_gen ~ 1/W, tau_mem ~ n/W), the (n, p) phase
      diagram, and the regime n > n*(p) where memorisation never comes.

total 202s
```
