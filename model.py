"""
Why Diffusion Models Don't Memorize from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - noise_schedule
import torch

def noise_schedule(T=1000, beta_1=1e-4, beta_T=2e-2):
    """
    Construct the linear noise schedule and its corresponding
    diffusion-time mapping.

    Args:
        T (int): Number of diffusion steps.
        beta_1 (float): Initial noise variance.
        beta_T (float): Final noise variance.

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            alpha_bar: Cumulative product of (1 - beta), including
                       alpha_bar[0] = 1.
            t: Corresponding diffusion times, where
               t[k] = -0.5 * log(alpha_bar[k]).

            Both tensors have length T + 1 and dtype torch.float32.
    """
    if not isinstance(T, int) or isinstance(T, bool) or T < 1:
        raise ValueError("T must be a positive integer.")

    if not (0.0 < beta_1 < 1.0 and 0.0 < beta_T < 1.0):
        raise ValueError("beta_1 and beta_T must be between 0 and 1.")

    # Generate T linearly spaced noise variances using float64.
    betas = torch.linspace(
        beta_1,
        beta_T,
        steps=T,
        dtype=torch.float64
    )

    # Calculate cumulative products of (1 - beta_k).
    # Prepend 1.0 to represent the initial diffusion step k = 0.
    alpha_bar = torch.cat([
        torch.ones(1, dtype=torch.float64),
        torch.cumprod(1.0 - betas, dim=0)
    ])

    # Map discrete diffusion steps to the paper's continuous time.
    t = -0.5 * torch.log(alpha_bar)

    # Convert both outputs to float32 as required.
    alpha_bar = alpha_bar.to(torch.float32)
    t = t.to(torch.float32)

    return alpha_bar, t

# Step 2 - gmm_denoiser
def gmm_denoiser(x, alpha_bar_t, mu):
    """
    Compute the exact noise prediction for a symmetric
    two-component Gaussian mixture.

    The data distribution is:
        P0 = 0.5 * N(mu, I_d) + 0.5 * N(-mu, I_d)

    The score of the noisy mixture is:
        s(x, t) = mu * e^(-t) * tanh(x · mu * e^(-t)) - x

    The corresponding noise prediction is:
        epsilon(x, t) = -sqrt(Delta_t) * s(x, t)

    Args:
        x (torch.Tensor): Noisy input points of shape (B, d).
        alpha_bar_t (float or torch.Tensor): Cumulative noise
            schedule value. Accepts a scalar or shape (B, 1).
        mu (torch.Tensor): Mean vector of shape (d,).

    Returns:
        torch.Tensor: Predicted noise of shape (B, d).
    """

    # Ensure alpha_bar_t and mu match the input's dtype and device.
    alpha_bar_t = torch.as_tensor(
        alpha_bar_t,
        dtype=x.dtype,
        device=x.device
    )

    mu = torch.as_tensor(
        mu,
        dtype=x.dtype,
        device=x.device
    )

    # Compute e^(-t) = sqrt(alpha_bar_t).
    sqrt_alpha_bar = torch.sqrt(alpha_bar_t)

    # Compute the remaining noise variance.
    delta_t = 1.0 - alpha_bar_t

    # Calculate the projection of each noisy point onto the mean vector.
    projection = torch.sum(x * mu, dim=-1, keepdim=True)

    # Calculate the exact score of the noisy Gaussian mixture.
    score = (
        sqrt_alpha_bar
        * mu
        * torch.tanh(sqrt_alpha_bar * projection)
        - x
    )

    # Convert the score into the corresponding noise prediction.
    noise_pred = -torch.sqrt(delta_t) * score

    return noise_pred

# Step 3 - empirical_denoiser
def empirical_denoiser(x, alpha_bar_t, train):
    """
    Compute the empirical noise prediction for a finite training dataset.

    The empirical distribution is a Gaussian mixture whose component
    centers are the noise-scaled training samples:

        sqrt(alpha_bar_t) * train

    The Gaussian weights are computed using a numerically stable
    softmax over the training samples.

    Args:
        x (torch.Tensor): Noisy input points of shape (B, d).
        alpha_bar_t (float or torch.Tensor): Cumulative noise level.
            Accepts a scalar, a 0-D tensor, or a tensor of shape (B, 1).
        train (torch.Tensor): Training samples of shape (n, d).

    Returns:
        torch.Tensor: Empirical noise prediction of shape (B, d).
    """

    # Validate input dimensions.
    if x.ndim != 2 or train.ndim != 2:
        raise ValueError("x and train must be 2-dimensional tensors.")

    if x.shape[1] != train.shape[1]:
        raise ValueError("x and train must have the same feature dimension.")

    if train.shape[0] == 0:
        raise ValueError("The training dataset must not be empty.")

    # Convert the noise level to a tensor with the correct dtype and device.
    alpha_bar_t = torch.as_tensor(
        alpha_bar_t,
        dtype=torch.float64,
        device=x.device
    )

    # Normalize the noise-level shape to (B, 1).
    if alpha_bar_t.ndim == 0:
        alpha_bar_t = alpha_bar_t.reshape(1, 1)
    elif alpha_bar_t.ndim == 1:
        alpha_bar_t = alpha_bar_t.reshape(-1, 1)
    elif alpha_bar_t.ndim != 2 or alpha_bar_t.shape[1] != 1:
        raise ValueError("alpha_bar_t must be a scalar or have shape (B, 1).")

    if alpha_bar_t.shape[0] not in (1, x.shape[0]):
        raise ValueError("alpha_bar_t must contain either one value or B values.")

    if not torch.isfinite(alpha_bar_t).all():
        raise ValueError("alpha_bar_t must contain finite values.")

    if torch.any(alpha_bar_t < 0) or torch.any(alpha_bar_t >= 1):
        raise ValueError("alpha_bar_t must satisfy 0 <= alpha_bar_t < 1.")

    # Perform calculations in float64 for numerical stability.
    x_calc = x.to(torch.float64)
    train_calc = train.to(device=x.device, dtype=torch.float64)

    # Compute the signal scaling and remaining noise variance.
    sqrt_alpha_bar = torch.sqrt(alpha_bar_t)
    delta_t = 1.0 - alpha_bar_t

    # Scale the training samples, not the noisy input.
    # These are the Gaussian centers at the current diffusion time.
    centers = sqrt_alpha_bar.unsqueeze(1) * train_calc.unsqueeze(0)

    # Calculate squared Euclidean distances from each noisy input
    # to every noise-scaled training sample.
    distances = torch.sum(
        (x_calc.unsqueeze(1) - centers) ** 2,
        dim=-1
    )

    # Compute numerically stable Gaussian likelihood logits.
    # Subtracting the minimum distance does not change the softmax.
    min_distances = distances.min(dim=1, keepdim=True).values

    logits = -(
        distances - min_distances
    ) / (2.0 * delta_t)

    # Normalize the likelihood weights over all training samples.
    weights = torch.softmax(logits, dim=1)

    # Compute the weighted average of the original training samples.
    weighted_train = weights @ train_calc

    # Calculate the empirical noise prediction.
    noise_pred = (
        x_calc - sqrt_alpha_bar * weighted_train
    ) / torch.sqrt(delta_t)

    # Return the prediction using the original input dtype.
    return noise_pred.to(dtype=x.dtype)

