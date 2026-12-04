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

