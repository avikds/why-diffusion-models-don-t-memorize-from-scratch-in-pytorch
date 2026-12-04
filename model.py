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

# Step 4 - sde_sample
import math


@torch.no_grad()
def sde_sample(denoiser, x, alpha_bar, n_steps, generator=None):
    """
    Generate samples by integrating the reverse diffusion process
    from pure Gaussian noise to the data distribution.

    Uses the Euler-Maruyama method to solve the backward SDE.

    Args:
        denoiser (callable): Noise predictor accepting (x, k), where
            x has shape (M, d) and k has shape (M,).
        x (torch.Tensor): Initial Gaussian noise of shape (M, d).
        alpha_bar (torch.Tensor): Cumulative noise schedule of
            length T + 1, with alpha_bar[0] = 1.
        n_steps (int): Number of reverse diffusion integration steps.
        generator (torch.Generator, optional): Random number generator
            used to generate reproducible Gaussian noise.

    Returns:
        torch.Tensor: Generated samples of shape (M, d).
    """

    if x.ndim != 2:
        raise ValueError("x must have shape (M, d).")

    if alpha_bar.ndim != 1 or alpha_bar.numel() < 2:
        raise ValueError("alpha_bar must be a 1D tensor of length T + 1.")

    if not isinstance(n_steps, int) or isinstance(n_steps, bool) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer.")

    # Total number of diffusion steps.
    T = alpha_bar.numel() - 1

    # Construct the reverse-time step indices using integer division.
    # The sequence starts at T and ends at 0.
    steps = [
        T * (n_steps - i) // n_steps
        for i in range(n_steps + 1)
    ]

    # Integrate the backward diffusion process.
    for i in range(n_steps):

        # Current and next diffusion indices.
        a = steps[i]
        b = steps[i + 1]

        # Obtain the cumulative noise levels.
        alpha_a = alpha_bar[a].item()
        alpha_b = alpha_bar[b].item()

        # Convert discrete diffusion indices into continuous time.
        t_a = -0.5 * math.log(alpha_a)
        t_b = -0.5 * math.log(alpha_b)

        # Time interval for this reverse diffusion step.
        dt = t_a - t_b

        if dt < 0:
            raise ValueError("alpha_bar must produce nonnegative reverse-time intervals.")

        # Create a long tensor containing the current step index
        # for every sample in the batch.
        k = torch.full(
            (x.shape[0],),
            a,
            dtype=torch.long,
            device=x.device
        )

        # Compute the predicted noise.
        epsilon = denoiser(x, k)

        # Convert the noise prediction into the score function.
        score = -epsilon / math.sqrt(1.0 - alpha_a)

        # Euler-Maruyama deterministic update.
        x = x + (x + 2.0 * score) * dt

        # Add stochastic noise except on the final step,
        # which lands at diffusion index zero.
        if i < n_steps - 1:

            z = torch.randn(
                x.shape,
                generator=generator,
                dtype=x.dtype,
                device=x.device
            )

            x = x + math.sqrt(2.0 * dt) * z

    return x

# Step 5 - memorized_fraction
def memorized_fraction(samples, train, k=1 / 3):
    """
    Calculate the fraction of generated samples classified as memorized.

    A generated sample is considered memorized when the ratio of its
    distance to the nearest training point and its distance to the
    second-nearest training point is strictly less than k.

    Args:
        samples (torch.Tensor): Generated samples of shape (M, d).
        train (torch.Tensor): Training samples of shape (n, d),
            where n >= 2.
        k (float): Memorization threshold. Defaults to 1/3.

    Returns:
        float: Fraction of generated samples classified as memorized.
    """

    # Validate input dimensions.
    if samples.ndim != 2 or train.ndim != 2:
        raise ValueError("samples and train must be 2-dimensional tensors.")

    if samples.shape[1] != train.shape[1]:
        raise ValueError("samples and train must have the same feature dimension.")

    if train.shape[0] < 2:
        raise ValueError("At least two training samples are required.")

    if samples.shape[0] == 0:
        raise ValueError("At least one generated sample is required.")

    if k < 0:
        raise ValueError("k must be non-negative.")

    # Calculate pairwise Euclidean distances between generated samples
    # and all training samples using float64 for numerical precision.
    distances = torch.cdist(
        samples.to(torch.float64),
        train.to(device=samples.device, dtype=torch.float64),
        p=2
    )

    # Obtain the two smallest distances for each generated sample.
    nearest_distances = torch.topk(
        distances,
        k=2,
        dim=1,
        largest=False
    ).values

    # Extract nearest and second-nearest training-point distances.
    first_nearest = nearest_distances[:, 0]
    second_nearest = nearest_distances[:, 1]

    # Apply the strict memorization criterion.
    # Cross-multiplication avoids division by zero.
    memorized = first_nearest < k * second_nearest

    # Return the fraction of memorized samples as a Python float.
    return memorized.to(torch.float64).mean().item()

# Step 6 - frechet_distance
def frechet_distance(a, b):
    """
    Compute the Fréchet distance between two Gaussian distributions
    fitted to two sets of sample points.

    The distance is calculated as:

        ||mean_a - mean_b||^2
        + Tr(C_a + C_b - 2 * sqrt(C_a^(1/2) C_b C_a^(1/2)))

    Sample covariance matrices use the unbiased estimator (N - 1).

    Args:
        a (torch.Tensor): First set of points of shape (Na, d).
        b (torch.Tensor): Second set of points of shape (Nb, d).

    Returns:
        float: Fréchet distance between the fitted Gaussian distributions.
    """

    # Validate input dimensions.
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Both inputs must be 2-dimensional tensors.")

    if a.shape[1] != b.shape[1]:
        raise ValueError("Both datasets must have the same feature dimension.")

    if a.shape[0] < 2 or b.shape[0] < 2:
        raise ValueError("Each dataset must contain at least two samples.")

    # Perform all calculations in float64 for numerical precision.
    a = a.to(dtype=torch.float64)
    b = b.to(device=a.device, dtype=torch.float64)

    # Calculate the means of both datasets.
    mean_a = a.mean(dim=0)
    mean_b = b.mean(dim=0)

    # Center the datasets around their respective means.
    centered_a = a - mean_a
    centered_b = b - mean_b

    # Calculate unbiased covariance matrices using N - 1.
    cov_a = (centered_a.T @ centered_a) / (a.shape[0] - 1)
    cov_b = (centered_b.T @ centered_b) / (b.shape[0] - 1)

    # Ensure the covariance matrices are symmetric.
    cov_a = 0.5 * (cov_a + cov_a.T)
    cov_b = 0.5 * (cov_b + cov_b.T)

    # Compute the eigendecomposition of covariance matrix A.
    eigenvalues_a, eigenvectors_a = torch.linalg.eigh(cov_a)

    # Clamp negative eigenvalues to zero before taking square roots.
    sqrt_eigenvalues_a = torch.sqrt(
        torch.clamp(eigenvalues_a, min=0.0)
    )

    # Reconstruct the symmetric square root of covariance matrix A.
    sqrt_cov_a = (
        eigenvectors_a * sqrt_eigenvalues_a.unsqueeze(0)
    ) @ eigenvectors_a.T

    # Construct the symmetric matrix:
    # C_a^(1/2) @ C_b @ C_a^(1/2).
    middle = sqrt_cov_a @ cov_b @ sqrt_cov_a

    # Remove small numerical asymmetries before eigendecomposition.
    middle = 0.5 * (middle + middle.T)

    # Compute eigenvalues of the middle matrix.
    eigenvalues_middle = torch.linalg.eigvalsh(middle)

    # The trace of the matrix square root equals the sum
    # of the square roots of its non-negative eigenvalues.
    trace_sqrt = torch.sqrt(
        torch.clamp(eigenvalues_middle, min=0.0)
    ).sum()

    # Calculate the squared Euclidean distance between the means.
    mean_distance = torch.sum((mean_a - mean_b) ** 2)

    # Calculate the trace contribution from both covariance matrices.
    covariance_distance = (
        torch.trace(cov_a)
        + torch.trace(cov_b)
        - 2.0 * trace_sqrt
    )

    # Combine the mean and covariance contributions.
    distance = mean_distance + covariance_distance

    # Protect against tiny negative values caused by floating-point errors.
    distance = torch.clamp(distance, min=0.0)

    # Return a standard Python float.
    return distance.item()

# Step 7 - denoising_loss
@torch.no_grad()
def denoising_loss(denoiser, x0, alpha_bar, k, xi):
    """
    Evaluate the denoising loss at a fixed diffusion noise level.

    For each noise draw, generate noisy samples using:

        x_t = sqrt(alpha_bar[k]) * x0
              + sqrt(1 - alpha_bar[k]) * xi

    Call the denoiser separately for each noise draw and calculate
    the mean squared prediction error, summed over feature dimensions.

    Args:
        denoiser (callable): Noise predictor accepting (x, k).
        x0 (torch.Tensor): Clean data points of shape (n, d).
        alpha_bar (torch.Tensor): Cumulative noise schedule
            of length T + 1.
        k (int): Diffusion step index.
        xi (torch.Tensor): Pre-generated Gaussian noise
            of shape (N, n, d).

    Returns:
        float: Average denoising loss over all noise draws
               and clean data points.
    """

    # Validate input dimensions.
    if x0.ndim != 2:
        raise ValueError("x0 must have shape (n, d).")

    if xi.ndim != 3:
        raise ValueError("xi must have shape (N, n, d).")

    if xi.shape[1:] != x0.shape:
        raise ValueError("xi must have shape (N, n, d), matching x0.")

    if xi.shape[0] == 0 or x0.shape[0] == 0:
        raise ValueError("At least one noise draw and one data point are required.")

    if alpha_bar.ndim != 1:
        raise ValueError("alpha_bar must be a 1-dimensional tensor.")

    # Convert the diffusion step index to a Python integer.
    k = int(k.item()) if isinstance(k, torch.Tensor) else int(k)

    if k < 0 or k >= alpha_bar.numel():
        raise ValueError("k must be a valid index in alpha_bar.")

    # Match the clean data's device and dtype.
    xi = xi.to(device=x0.device, dtype=x0.dtype)

    # Retrieve the cumulative noise level.
    alpha_t = alpha_bar[k].to(
        device=x0.device,
        dtype=x0.dtype
    )

    # Calculate the signal and noise scaling factors.
    signal_scale = torch.sqrt(alpha_t)
    noise_scale = torch.sqrt(1.0 - alpha_t)

    # Number of noise draws and clean data points.
    N, n, d = xi.shape

    # Create one step-index tensor for all data points.
    k_batch = torch.full(
        (n,),
        k,
        dtype=torch.long,
        device=x0.device
    )

    total_loss = 0.0

    # Process each noise draw separately.
    for i in range(N):

        # Generate noisy samples for the current draw.
        # Shape: (n, d).
        x_t = (
            signal_scale * x0
            + noise_scale * xi[i]
        )

        # Predict the injected noise for this draw.
        # The denoiser is called exactly once per draw.
        predicted_noise = denoiser(x_t, k_batch)

        if predicted_noise.shape != xi[i].shape:
            raise ValueError(
                "The denoiser must return predictions matching the noise shape."
            )

        # Calculate squared prediction error.
        # Sum over feature dimensions and average over data points.
        loss = (
            (predicted_noise - xi[i]) ** 2
        ).sum(dim=-1).mean()

        total_loss += loss.item()

    # Average the loss over all noise draws.
    return total_loss / N

# Step 8 - Denoiser
import torch.nn as nn
import torch.nn.functional as F


class Denoiser(nn.Module):
    """
    Residual denoising network that predicts injected Gaussian noise.

    Architecture:
        Input layer: Linear(d, W)

        Three residual blocks:
            h = norm(h + fc2(silu(fc1(h + e))))

        Output layer: Linear(W, d)

    where e is the sinusoidal embedding of the diffusion step.
    """

    def __init__(self, d, W):
        super().__init__()

        if W % 2 != 0:
            raise ValueError("W must be an even number.")

        self.W = W

        # Project input data into the hidden dimension.
        self.inp = nn.Linear(d, W)

        # First and second linear transformations in each residual block.
        self.fc1 = nn.ModuleList([
            nn.Linear(W, W) for _ in range(3)
        ])

        self.fc2 = nn.ModuleList([
            nn.Linear(W, W) for _ in range(3)
        ])

        # Layer normalization for the three residual blocks.
        self.norm = nn.ModuleList([
            nn.LayerNorm(W) for _ in range(3)
        ])

        # Project hidden representations back to the data dimension.
        self.out = nn.Linear(W, d)

    def time_embedding(self, k):
        """
        Generate sinusoidal embeddings for diffusion-step indices.

        The frequencies are defined as:

            f_j = 10000^(-j / (W / 2))

        The first half of the embedding contains sine values,
        and the second half contains cosine values.

        Args:
            k (torch.Tensor): Long tensor of shape (B,) containing
                diffusion-step indices.

        Returns:
            torch.Tensor: Time embeddings of shape (B, W).
        """

        # Generate frequency indices on the same device as k.
        j = torch.arange(
            self.W // 2,
            device=k.device,
            dtype=torch.float32
        )

        # Calculate the sinusoidal frequencies.
        frequencies = torch.exp(
            -math.log(10000.0) * j / (self.W / 2)
        )

        # Convert integer step indices to float and calculate angles.
        angles = k.to(torch.float32).unsqueeze(1) * frequencies.unsqueeze(0)

        # Concatenate sine and cosine embeddings.
        embedding = torch.cat(
            [
                torch.sin(angles),
                torch.cos(angles)
            ],
            dim=1
        )

        return embedding

    def forward(self, x, k):
        """
        Predict injected noise from noisy inputs and diffusion steps.

        Args:
            x (torch.Tensor): Noisy input points of shape (B, d).
            k (torch.Tensor): Long tensor of shape (B,) containing
                one diffusion-step index per input row.

        Returns:
            torch.Tensor: Predicted noise of shape (B, d).
        """

        # Embed the diffusion-step indices.
        e = self.time_embedding(k)

        # Project the noisy input into the hidden representation.
        h = self.inp(x)

        # Apply the three residual blocks.
        for i in range(3):

            # Apply the first linear layer with time information.
            residual = self.fc1[i](h + e)

            # Apply SiLU activation and the second linear layer.
            residual = self.fc2[i](F.silu(residual))

            # Add the residual connection and normalize.
            h = self.norm[i](h + residual)

        # Project the final hidden representation to the data dimension.
        return self.out(h)

# Step 9 - train_denoiser
def train_denoiser(
    model,
    train,
    alpha_bar,
    n_steps,
    batch_size,
    lr,
    generator,
    eval_at=(),
    evaluate=None
):
    """
    Train a noise-prediction network using the Adam optimizer.

    At every training step:
        1. Sample training points with replacement.
        2. Sample one diffusion step per training point.
        3. Generate Gaussian noise.
        4. Construct noisy training points.
        5. Calculate the noise-prediction loss.
        6. Perform one Adam optimization step.

    At selected checkpoints, evaluate the model and record metrics.

    Args:
        model (nn.Module): Denoising neural network.
        train (torch.Tensor): Training dataset of shape (n, d).
        alpha_bar (torch.Tensor): Cumulative noise schedule
            of length T + 1.
        n_steps (int): Number of optimization steps.
        batch_size (int): Requested training batch size.
        lr (float): Adam learning rate.
        generator (torch.Generator): Random number generator.
        eval_at (iterable): Training steps at which evaluation
            should be performed.
        evaluate (callable, optional): Evaluation function that
            accepts the model and returns a dictionary of metrics.

    Returns:
        list: Evaluation records in the format:
            [{"step": tau, **metrics}, ...]
    """

    # Validate the training dataset.
    if train.ndim != 2 or train.shape[0] == 0:
        raise ValueError("train must have shape (n, d) with n > 0.")

    if n_steps < 0:
        raise ValueError("n_steps must be non-negative.")

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    # Total number of diffusion steps.
    T = len(alpha_bar) - 1

    # Actual batch size cannot exceed the training dataset size.
    n = train.shape[0]
    B = min(batch_size, n)

    # Initialize the Adam optimizer.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    # Store evaluation results.
    records = []

    # Convert evaluation checkpoints into a set for fast lookup.
    eval_steps = set(eval_at)

    # Start training mode.
    model.train()

    # Perform the requested number of optimization steps.
    for tau in range(1, n_steps + 1):

        # --------------------------------------------------
        # 1. Sample training points with replacement.
        # --------------------------------------------------
        idx = torch.randint(
            0,
            n,
            (B,),
            generator=generator
        )

        x0 = train[idx]

        # --------------------------------------------------
        # 2. Sample one diffusion step per training point.
        # --------------------------------------------------
        k = torch.randint(
            1,
            T + 1,
            (B,),
            generator=generator
        )

        # --------------------------------------------------
        # 3. Generate Gaussian noise.
        # --------------------------------------------------
        xi = torch.randn(
            B,
            train.shape[1],
            generator=generator
        )

        # --------------------------------------------------
        # 4. Construct the noisy training samples.
        # --------------------------------------------------
        alpha_t = alpha_bar[k].unsqueeze(1)

        x_t = (
            torch.sqrt(alpha_t) * x0
            + torch.sqrt(1.0 - alpha_t) * xi
        )

        # --------------------------------------------------
        # 5. Calculate the noise-prediction loss.
        # --------------------------------------------------
        predicted_noise = model(x_t, k)

        loss = (
            (predicted_noise - xi) ** 2
        ).sum(dim=1).mean()

        # --------------------------------------------------
        # 6. Perform one Adam optimization step.
        # --------------------------------------------------
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        # --------------------------------------------------
        # 7. Evaluate the model at requested checkpoints.
        # --------------------------------------------------
        if tau in eval_steps and evaluate is not None:

            # Switch to evaluation mode.
            model.eval()

            try:
                # Collect evaluation metrics.
                metrics = evaluate(model)

                # Record the current training step and metrics.
                records.append({
                    "step": tau,
                    **metrics
                })

            finally:
                # Restore training mode.
                model.train()

    return records

# Step 10 - find_timescales
def find_timescales(steps, quality, f_mem, tol=3.0, f_thresh=0.05):
    """
    Extract the generalisation and memorisation timescales
    from the training evaluation curves.

    tau_gen:
        First training step where the sample-quality distance
        is at most tol times the minimum quality distance.

    tau_mem:
        First training time when the memorised fraction exceeds
        f_thresh. The crossing time is linearly interpolated
        between the surrounding checkpoints.

    window:
        Ratio of memorisation time to generalisation time.

    Args:
        steps (list): Increasing training checkpoints.
        quality (list): Sample-quality distances at each checkpoint.
            Lower values indicate better sample quality.
        f_mem (list): Memorised fractions at each checkpoint.
        tol (float): Quality threshold multiplier. Defaults to 3.0.
        f_thresh (float): Memorisation threshold. Defaults to 0.05.

    Returns:
        dict: Dictionary containing:
            tau_gen: Generalisation time.
            tau_mem: Interpolated memorisation time or None.
            window: Ratio tau_mem / tau_gen or None.
    """

    # Validate input lengths.
    if len(steps) == 0:
        raise ValueError("At least one training checkpoint is required.")

    if len(steps) != len(quality) or len(steps) != len(f_mem):
        raise ValueError("steps, quality, and f_mem must have equal lengths.")

    # Find the minimum sample-quality distance.
    min_quality = min(quality)

    # Determine the generalisation quality threshold.
    quality_threshold = tol * min_quality

    # Find the first checkpoint satisfying the quality threshold.
    tau_gen = None

    for i, q in enumerate(quality):
        if q <= quality_threshold:
            tau_gen = steps[i]
            break

    # Find the first checkpoint where memorisation exceeds
    # the specified threshold.
    tau_mem = None

    for i, f in enumerate(f_mem):

        if f > f_thresh:

            # If the threshold is already exceeded at the first
            # checkpoint, use the first recorded training step.
            if i == 0:
                tau_mem = float(steps[0])

            else:
                # Retrieve the two checkpoints surrounding the crossing.
                s_prev = steps[i - 1]
                s_curr = steps[i]

                f_prev = f_mem[i - 1]
                f_curr = f_mem[i]

                # Linearly interpolate the memorisation crossing time.
                tau_mem = float(
                    s_prev
                    + (f_thresh - f_prev)
                    / (f_curr - f_prev)
                    * (s_curr - s_prev)
                )

            break

    # Calculate the ratio between memorisation and generalisation times.
    if tau_mem is not None and tau_gen is not None and tau_gen != 0:
        window = float(tau_mem / tau_gen)
    else:
        window = None

    return {
        "tau_gen": tau_gen,
        "tau_mem": tau_mem,
        "window": window
    }

# Step 11 - rf_matrices
def rf_matrices(W, x, t, xi):
    """
    Construct the two matrices U and V for the random-features
    score model.

    The noisy data points are:

        x_t = exp(-t) * x + sqrt(Delta_t) * xi

    where:

        Delta_t = 1 - exp(-2t)

    The random feature vector is:

        phi = tanh(W @ x_t / sqrt(d))

    The returned matrices are:

        U = average(phi @ phi.T)   with shape (p, p)
        V = average(phi @ xi.T)    with shape (p, d)

    Averages are taken over all noise draws and data points.

    Args:
        W (torch.Tensor): Frozen first-layer weights of shape (p, d).
        x (torch.Tensor): Clean data points of shape (n, d).
        t (float): Fixed diffusion time.
        xi (torch.Tensor): Gaussian noise of shape (N, n, d).

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            U: Feature covariance matrix of shape (p, p).
            V: Feature-noise cross-covariance matrix of shape (p, d).
    """

    # Validate input dimensions.
    if W.ndim != 2 or x.ndim != 2 or xi.ndim != 3:
        raise ValueError(
            "Expected W (p, d), x (n, d), and xi (N, n, d)."
        )

    p, d = W.shape
    n = x.shape[0]
    N = xi.shape[0]

    if x.shape[1] != d or xi.shape[1:] != x.shape:
        raise ValueError(
            "The feature dimensions and noise dimensions must match."
        )

    if N == 0 or n == 0 or d == 0:
        raise ValueError("The input datasets must have nonzero dimensions.")

    if t < 0:
        raise ValueError("Diffusion time t must be non-negative.")

    # Calculate the signal scaling and diffusion noise variance.
    signal_scale = math.exp(-t)
    delta_t = 1.0 - math.exp(-2.0 * t)
    noise_scale = math.sqrt(delta_t)

    # Construct noisy data points for every draw and training sample.
    # Shape: (N, n, d).
    x_t = (
        signal_scale * x.unsqueeze(0)
        + noise_scale * xi
    )

    # Calculate frozen random features using the tanh activation.
    # Shape: (N, n, p).
    phi = torch.tanh(
        (x_t @ W.T) / math.sqrt(d)
    )

    # Flatten the noise-draw and sample dimensions.
    # Shape: (N*n, p).
    phi_flat = phi.reshape(N * n, p)

    # Flatten the corresponding injected noise.
    # Shape: (N*n, d).
    xi_flat = xi.reshape(N * n, d)

    # Calculate U: average outer product of feature vectors.
    # Shape: (p, p).
    U = (phi_flat.T @ phi_flat) / (N * n)

    # Calculate V: average outer product of features and injected noise.
    # Shape: (p, d).
    V = (phi_flat.T @ xi_flat) / (N * n)

    return U, V

# Step 12 - rf_loss
def rf_loss(A, U, V, t):
    """
    Compute the quadratic training loss of the random-features
    score model.

    The loss is defined as:

        L(A) = 1
             + Delta_t / (d * p) * Tr(A.T @ A @ U)
             + 2 * sqrt(Delta_t) / (d * sqrt(p)) * Tr(A @ V)

    where:

        Delta_t = 1 - exp(-2t)

    Args:
        A (torch.Tensor): Trainable second-layer weights
            of shape (d, p).
        U (torch.Tensor): Feature covariance matrix
            of shape (p, p).
        V (torch.Tensor): Feature-noise cross-covariance matrix
            of shape (p, d).
        t (float): Fixed diffusion time.

    Returns:
        float: Scalar random-features training loss.
    """

    # Determine the data and random-feature dimensions.
    d, p = A.shape

    # Calculate the diffusion noise variance.
    delta_t = 1.0 - math.exp(-2.0 * t)

    # Calculate the quadratic contribution:
    # Tr(A.T @ A @ U).
    quadratic_term = torch.trace(
        A.T @ A @ U
    )

    # Calculate the linear contribution:
    # Tr(A @ V).
    linear_term = torch.trace(
        A @ V
    )

    # Combine all terms of the quadratic training loss.
    loss = (
        1.0
        + (delta_t / (d * p)) * quadratic_term
        + (2.0 * math.sqrt(delta_t) / (d * math.sqrt(p))) * linear_term
    )

    # Return the result as a standard Python float.
    return loss.item()

# Step 13 - rf_gradient_flow
def rf_gradient_flow(U, V, taus, t, d):
    """
    Compute the exact gradient-flow solution of the random-features
    score model at the requested training times.

    The gradient-flow equation is:

        dA/dtau = -2 * Delta_t * (d/p) * A @ U
                  -2 * d * sqrt(Delta_t) / sqrt(p) * V.T

    with initial condition:

        A(0) = 0

    The solution is obtained using the eigendecomposition:

        U = Q @ diag(lambda) @ Q.T

        A(tau) = -sqrt(p / Delta_t) * V.T @ Q
                 @ diag(g(lambda)) @ Q.T

    where:

        g(lambda) = (1 - exp(-c * lambda)) / lambda

        c = 2 * Delta_t * d * tau / p

    For eigenvalues below 1e-12, use the limiting value g(lambda) = c.

    Args:
        U (torch.Tensor): Feature covariance matrix of shape (p, p).
        V (torch.Tensor): Feature-noise cross-covariance matrix
            of shape (p, d).
        taus (iterable): Training times at which to evaluate A(tau).
        t (float): Fixed diffusion time.
        d (int): Data dimension.

    Returns:
        list[torch.Tensor]: One tensor of shape (d, p) for
            each requested training time.
    """

    # Determine the number of random features.
    p = U.shape[0]

    # Calculate the diffusion noise variance.
    delta_t = 1.0 - math.exp(-2.0 * t)

    # Validate matrix dimensions.
    if U.ndim != 2 or U.shape[0] != U.shape[1]:
        raise ValueError("U must be a square matrix of shape (p, p).")

    if V.ndim != 2 or V.shape[0] != p or V.shape[1] != d:
        raise ValueError("V must have shape (p, d).")

    if d <= 0 or p <= 0:
        raise ValueError("Both d and p must be positive.")

    if t < 0:
        raise ValueError("Diffusion time t must be non-negative.")

    # At t = 0, Delta_t = 0 and the gradient flow remains at A(0) = 0.
    if delta_t == 0.0:
        return [torch.zeros_like(V.T) for _ in taus]

    # Diagonalize U once using its symmetric eigendecomposition.
    eigenvalues, Q = torch.linalg.eigh(U)

    # Calculate the matrix product shared by every training time.
    VtQ = V.T @ Q

    results = []

    # Evaluate the exact solution at every requested training time.
    for tau in taus:

        if tau < 0:
            raise ValueError("Training times must be non-negative.")

        # Calculate the time-dependent constant.
        c = 2.0 * delta_t * d * tau / p

        # Allocate the spectral function values.
        g = torch.empty_like(eigenvalues)

        # Eigenvalues below 1e-12 use the limiting value g = c.
        # This also handles zero and slightly negative eigenvalues.
        small = eigenvalues < 1e-12
        large = ~small

        g[small] = c

        # Use expm1 for better numerical accuracy when c * lambda
        # is small but the eigenvalue is above the cutoff.
        g[large] = (
            -torch.expm1(-c * eigenvalues[large])
            / eigenvalues[large]
        )

        # Apply the spectral function to the eigenspace.
        # Scaling columns of VtQ is equivalent to multiplying
        # by diag(g) without explicitly constructing that matrix.
        solution = (
            -math.sqrt(p / delta_t)
            * ((VtQ * g.unsqueeze(0)) @ Q.T)
        )

        results.append(solution)

    return results

# Step 14 - rf_tau_mem
import numpy as np

def rf_tau_mem(t, psi_p, psi_n, n_quad=40):
    """
    Compute the theoretical memorisation time of the random-features
    score model using Gauss-Hermite quadrature.

    The activation function is sigma(z) = tanh(z), and the data
    distribution has unit variance.

    Computes the expectations:

        b_t = E[v * sigma(z(u, v))]

        a_t = E[sigma(z(u, v)) * u] / exp(-t)

        v_t2 = E[sigma(z(u, v)) * sigma(z(u, w))]
               - a_t^2 * exp(-2t)

        s_t2 = E[sigma(u)^2]
               - a_t^2 * exp(-2t)
               - v_t2 - b_t^2

    Then calculates:

        lambda_min = s_t2 + v_t2 *
                     (1 - sqrt(psi_p / psi_n))^2

        tau_mem = psi_p / (Delta_t * lambda_min)

    All Gaussian expectations are evaluated using tensor-product
    Gauss-Hermite quadrature for independent standard Gaussian
    variables.

    Args:
        t (float): Fixed diffusion time.
        psi_p (float): Random-feature aspect ratio.
        psi_n (float): Sample-size aspect ratio.
        n_quad (int): Number of Gauss-Hermite quadrature nodes
            per dimension. Defaults to 40.

    Returns:
        dict: Dictionary containing the theoretical quantities:
            a_t, b_t, v_t2, s_t2, lambda_min, tau_mem.
    """

    # Validate input parameters.
    if not isinstance(n_quad, int) or isinstance(n_quad, bool) or n_quad < 1:
        raise ValueError("n_quad must be a positive integer.")

    if not all(np.isfinite(value) for value in (t, psi_p, psi_n)):
        raise ValueError("All input parameters must be finite.")

    if t < 0:
        raise ValueError("Diffusion time t must be non-negative.")

    if psi_p <= 0 or psi_n <= 0:
        raise ValueError("psi_p and psi_n must be positive.")

    # Calculate the diffusion noise variance.
    exp_minus_t = np.exp(-t)
    delta_t = -np.expm1(-2.0 * t)
    sqrt_delta = np.sqrt(delta_t)

    # --------------------------------------------------
    # 1. Generate standard Gaussian Gauss-Hermite nodes.
    # --------------------------------------------------

    nodes, weights = np.polynomial.hermite_e.hermegauss(n_quad)

    # Normalize the quadrature weights to represent
    # expectations under a standard normal distribution.
    weights = weights / weights.sum()

    # --------------------------------------------------
    # 2. Compute a_t and b_t using a two-dimensional grid.
    # --------------------------------------------------

    u, v = np.meshgrid(nodes, nodes, indexing="ij")

    # Construct the product of the independent Gaussian weights.
    weights_2d = weights[:, None] * weights[None, :]

    # Compute the noisy Gaussian variable:
    # z(u, v) = exp(-t) * u + sqrt(Delta_t) * v.
    z_uv = exp_minus_t * u + sqrt_delta * v

    # Apply the tanh activation.
    sigma_uv = np.tanh(z_uv)

    # Calculate a_t.
    a_t = np.sum(
        weights_2d * sigma_uv * u
    ) / exp_minus_t

    # Calculate b_t.
    b_t = np.sum(
        weights_2d * sigma_uv * v
    )

    # --------------------------------------------------
    # 3. Compute v_t2 using a three-dimensional grid.
    # --------------------------------------------------

    # Generate independent standard Gaussian variables u, v, w.
    u3, v3, w3 = np.meshgrid(
        nodes,
        nodes,
        nodes,
        indexing="ij"
    )

    # Construct the three-dimensional product weights.
    weights_3d = (
        weights[:, None, None]
        * weights[None, :, None]
        * weights[None, None, :]
    )

    # Calculate z(u, v) and z(u, w).
    z_uv_3d = exp_minus_t * u3 + sqrt_delta * v3

    z_uw_3d = exp_minus_t * u3 + sqrt_delta * w3

    # Apply tanh to both correlated noisy variables.
    sigma_uv_3d = np.tanh(z_uv_3d)

    sigma_uw_3d = np.tanh(z_uw_3d)

    # Compute the joint expectation:
    # E[sigma(z(u,v)) * sigma(z(u,w))].
    expected_product = np.sum(
        weights_3d * sigma_uv_3d * sigma_uw_3d
    )

    # Calculate v_t squared.
    v_t2 = expected_product - a_t**2 * exp_minus_t**2

    # --------------------------------------------------
    # 4. Compute s_t2 using a one-dimensional expectation.
    # --------------------------------------------------

    # Calculate E[sigma(u)^2].
    expected_sigma_squared = np.sum(
        weights * np.tanh(nodes)**2
    )

    # Calculate s_t squared.
    s_t2 = (
        expected_sigma_squared
        - a_t**2 * exp_minus_t**2
        - v_t2
        - b_t**2
    )

    # --------------------------------------------------
    # 5. Calculate the minimum spectral eigenvalue.
    # --------------------------------------------------

    lambda_min = (
        s_t2
        + v_t2 * (
            1.0 - np.sqrt(psi_p / psi_n)
        )**2
    )

    # --------------------------------------------------
    # 6. Calculate the theoretical memorisation time.
    # --------------------------------------------------

    # At zero diffusion noise, the predicted timescale diverges.
    if delta_t == 0.0:
        tau_mem = float("inf")
    else:
        tau_mem = psi_p / (delta_t * lambda_min)

    # Return all theoretical quantities as Python floats.
    return {
        "a_t": float(a_t),
        "b_t": float(b_t),
        "v_t2": float(v_t2),
        "s_t2": float(s_t2),
        "lambda_min": float(lambda_min),
        "tau_mem": float(tau_mem)
    }

