"""
Comparison of INR training: Uniform vs Poisson Disk Sampling
Uses JAX + Equinox with Random Fourier Features
"""

import os

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"
os.environ["XLA_FLAGS"] = "--xla_gpu_force_compilation_parallelism=8"

import equinox as eqx
import numpy as np
from jax import random as jr
from jax import numpy as jnp
import jax
from jaxtyping import PRNGKeyArray, Array, Float
import optax
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Literal
import scipy.stats.qmc as qmc
from torchvision import datasets
import dataclasses
from PIL import Image
import urllib.request

jax.config.update("jax_compilation_cache_dir", ".jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.default_matmul_precision("bfloat16")


@dataclasses.dataclass
class Config:
    """Configuration for INR training"""

    image_size: int = 128
    num_fourier_features: int = 32
    hidden_dim: int = 64
    num_layers: int = 4
    fourier_scale: float = 10.0

    batch_size: int = 1024
    num_steps: int = 2000
    lr: float = 1e-3
    weight_decay: float = 1e-4

    sampling_method: Literal["uniform", "sobol", "poisson"] = "uniform"

    # Visualization
    grad_norm_interval: int = 500
    save_dir: str = "outputs"

    def __str__(self):
        return f"{self.sampling_method}_ff{self.num_fourier_features}_h{self.hidden_dim}_l{self.num_layers}"


class RandomFourierFeatures(eqx.Module):
    """Random Fourier Feature embedding for 2D coordinates"""

    B: Float[Array, "num_features 2"]
    scale: float

    def __init__(
        self, num_features: int, scale: float, key: PRNGKeyArray, image_size: int = 128
    ):
        # Sample frequencies uniformly in log-scale
        # Min: 1 rotation per 1000 pixels, Max: 1 rotation per 1 pixel
        min_freq = image_size / 1000.0  # Low frequency
        max_freq = image_size / 1.0  # High frequency

        # Sample magnitudes uniformly in log-scale
        log_min = jnp.log(min_freq)
        log_max = jnp.log(max_freq)
        key, subkey = jr.split(key)
        log_freqs = jr.uniform(subkey, (num_features,), minval=log_min, maxval=log_max)
        freqs = jnp.exp(log_freqs)

        # Sample random directions uniformly
        key, subkey = jr.split(key)
        angles = jr.uniform(subkey, (num_features,), minval=0, maxval=2 * jnp.pi)

        # Construct B matrix: each row is a 2D frequency vector
        self.B = freqs[:, None] * jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)
        self.scale = scale  # Kept for compatibility, not used in log-uniform sampling

    def __call__(
        self, coords: Float[Array, "... 2"]
    ) -> Float[Array, "... num_features*2"]:
        """
        coords: (..., 2) in range [0, 1]
        returns: (..., num_features*2) fourier features
        """
        # Compute B @ coords^T, then apply sin and cos
        projected = coords @ self.B.T  # (..., num_features)
        return jnp.concatenate(
            [jnp.sin(2 * jnp.pi * projected), jnp.cos(2 * jnp.pi * projected)], axis=-1
        )


class INR(eqx.Module):
    """Implicit Neural Representation with Random Fourier Features"""

    fourier_features: RandomFourierFeatures
    layers: list
    final_layer: eqx.nn.Linear

    def __init__(
        self,
        num_fourier_features: int,
        hidden_dim: int,
        num_layers: int,
        fourier_scale: float,
        key: PRNGKeyArray,
        image_size: int = 128,
    ):
        keys = jr.split(key, num_layers + 2)

        # Fourier feature embedding
        self.fourier_features = RandomFourierFeatures(
            num_fourier_features, fourier_scale, keys[0], image_size=image_size
        )

        # MLP layers
        feature_dim = num_fourier_features * 2
        self.layers = []

        # First layer: fourier features -> hidden
        self.layers.append(eqx.nn.Linear(feature_dim, hidden_dim, key=keys[1]))

        # Hidden layers
        for i in range(num_layers - 1):
            self.layers.append(eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[i + 2]))

        # Final layer: hidden -> RGB
        self.final_layer = eqx.nn.Linear(hidden_dim, 3, key=keys[-1])

    def __call__(self, coords: Float[Array, "... 2"]) -> Float[Array, "... 3"]:
        """
        coords: (..., 2) normalized coordinates in [0, 1]
        returns: (..., 3) RGB values in [0, 1]
        """
        x = self.fourier_features(coords)

        for layer in self.layers:
            x = layer(x)
            x = jax.nn.relu(x)

        x = self.final_layer(x)
        x = jax.nn.sigmoid(x)

        return x


def load_test_image(target_size: int = 32) -> Float[Array, "H W 3"]:
    """Load the test image"""
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)

    lena_path = data_dir / "test_img.png"

    # Download if not cached
    if not lena_path.exists():
        print(f"Downloading Lena image to {lena_path}...")
        url = "https://pdimagearchive.org/api/download/collections/ogawa-kazumasa-s-hand-coloured-photographs-of-flowers-1896/40402285413_b86d1df929_c.jpg?format=jpg&download=pdia-541f33f7-1fd0-4cd3-b1e5-057bb8ab4bdb.jpg"
        urllib.request.urlretrieve(url, lena_path)

    # Load and resize
    image = Image.open(lena_path).convert("RGB")
    image = image.resize((target_size, target_size), Image.BILINEAR)
    image = np.array(image, dtype=np.float32) / 255.0

    return jnp.array(image)


def create_coordinate_grid(height: int, width: int) -> Float[Array, "H W 2"]:
    """Create normalized coordinate grid"""
    y = jnp.linspace(0, 1, height)
    x = jnp.linspace(0, 1, width)
    yy, xx = jnp.meshgrid(y, x, indexing="ij")
    coords = jnp.stack([xx, yy], axis=-1)
    return coords


def sample_coordinates_uniform(
    key: PRNGKeyArray, batch_size: int, image_size: int
) -> Float[Array, "batch 2"]:
    """Sample coordinates uniformly at random"""
    # Sample in [0, 1] range
    coords = jr.uniform(key, (batch_size, 2))
    return coords


def sample_coordinates_sobol(
    batch_size: int, image_size: int, offset: int = 0
) -> Float[Array, "batch 2"]:
    """Sample coordinates using Sobol quasi-random sequence"""
    sampler = qmc.Sobol(d=2, scramble=True, seed=42)

    # Skip to offset
    if offset > 0:
        sampler.fast_forward(offset)

    coords = sampler.random(batch_size)
    return jnp.array(coords, dtype=jnp.float32)


def sample_coordinates_poisson(
    key: PRNGKeyArray, batch_size: int, image_size: int, radius: float = 0.05
) -> Float[Array, "batch 2"]:
    """Sample coordinates using stratified/jittered sampling (fast blue-noise-like)"""
    # Determine grid size for stratification
    grid_size = int(jnp.ceil(jnp.sqrt(batch_size * 4)))
    cell_size = 1.0 / grid_size

    # Sample batch_size cells randomly from the grid
    key, subkey = jr.split(key)
    total_cells = grid_size * grid_size
    selected_cells = jr.choice(subkey, total_cells, (batch_size,), replace=False)

    # Convert cell indices to grid coordinates
    cell_x = (selected_cells % grid_size).astype(jnp.float32)
    cell_y = (selected_cells // grid_size).astype(jnp.float32)

    # Add random jitter within each cell
    key_x, key_y = jr.split(key)
    jitter_x = jr.uniform(key_x, (batch_size,))
    jitter_y = jr.uniform(key_y, (batch_size,))

    # Combine base position + jitter
    coords_x = (cell_x + jitter_x) * cell_size
    coords_y = (cell_y + jitter_y) * cell_size

    coords = jnp.stack([coords_x, coords_y], axis=1)
    return coords


def get_pixel_values(
    image: Float[Array, "H W 3"], coords: Float[Array, "batch 2"]
) -> Float[Array, "batch 3"]:
    """Get pixel values at given coordinates using bilinear interpolation"""
    H, W, _ = image.shape

    # Convert normalized coords [0, 1] to pixel coords
    x = coords[:, 0] * (W - 1)
    y = coords[:, 1] * (H - 1)

    # Bilinear interpolation
    x0 = jnp.floor(x).astype(jnp.int32)
    y0 = jnp.floor(y).astype(jnp.int32)
    x1 = jnp.minimum(x0 + 1, W - 1)
    y1 = jnp.minimum(y0 + 1, H - 1)

    # Compute weights
    wx = x - x0
    wy = y - y0

    # Get corner values
    v00 = image[y0, x0]
    v01 = image[y0, x1]
    v10 = image[y1, x0]
    v11 = image[y1, x1]

    # Bilinear interpolation
    wx = wx[:, None]
    wy = wy[:, None]
    values = (
        v00 * (1 - wx) * (1 - wy)
        + v01 * wx * (1 - wy)
        + v10 * (1 - wx) * wy
        + v11 * wx * wy
    )

    return values


def compute_loss(
    model: INR, coords: Float[Array, "batch 2"], target_values: Float[Array, "batch 3"]
) -> Float[Array, ""]:
    """Compute MSE loss"""
    predictions = jax.vmap(model)(coords)
    loss = jnp.mean((predictions - target_values) ** 2)
    return loss


def compute_gradient_norms(
    model: INR, image: Float[Array, "H W 3"], image_size: int
) -> tuple[Float[Array, "H W"], float, float]:
    """Compute gradient norm at each pixel location, plus total loss and PSNR"""
    coords = create_coordinate_grid(image_size, image_size)
    coords_flat = coords.reshape(-1, 2)
    target_values = image.reshape(-1, 3)

    # Compute predictions for all pixels
    predictions = jax.vmap(model)(coords_flat)

    # Compute total test loss (MSE)
    total_loss = jnp.mean((predictions - target_values) ** 2)

    # Compute PSNR
    psnr = -10 * jnp.log10(total_loss)

    def loss_per_point(m, coord, target):
        pred = m(coord)
        return jnp.sum((pred - target) ** 2)

    # Compute gradient for each point
    grad_fn = eqx.filter_grad(loss_per_point)

    def compute_grad_norm(coord, target):
        grads = grad_fn(model, coord, target)
        # Flatten all gradients and compute norm
        flat_grads = jax.tree.leaves(grads)
        flat_grads = [g.flatten() for g in flat_grads]
        all_grads = jnp.concatenate(flat_grads)
        return jnp.linalg.norm(all_grads)

    def scan_fn(carry, inputs):
        coord, target = inputs
        grad_norm = compute_grad_norm(coord, target)
        return carry, grad_norm

    _, grad_norms = jax.lax.scan(scan_fn, None, (coords_flat, target_values))
    grad_norms = grad_norms.reshape(image_size, image_size)

    return grad_norms, float(total_loss), float(psnr)


def train_inr(
    cfg: Config, image: Float[Array, "H W 3"], key: PRNGKeyArray
) -> tuple[INR, list[float], list[tuple[int, Float[Array, "H W"], float, float]]]:
    """Train an INR on a single image"""

    # Initialize model
    model_key, train_key = jr.split(key)
    model = INR(
        num_fourier_features=cfg.num_fourier_features,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        fourier_scale=cfg.fourier_scale,
        key=model_key,
        image_size=cfg.image_size,
    )

    # Initialize optimizer with cosine learning rate schedule
    lr_schedule = optax.cosine_decay_schedule(
        init_value=cfg.lr,
        decay_steps=cfg.num_steps,
        alpha=0.01,  # Decay to 1% of initial lr (100x reduction)
    )
    optimizer = optax.adamw(learning_rate=lr_schedule, weight_decay=cfg.weight_decay)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    # Training loop
    losses = []
    gradient_norms_list = []  # Will store (step, grad_norms, test_loss, psnr)
    sobol_offset = 0

    @eqx.filter_jit
    def train_step(model, opt_state, coords, target_values):
        loss, grads = eqx.filter_value_and_grad(compute_loss)(
            model, coords, target_values
        )

        updates, opt_state = optimizer.update(
            grads, opt_state, eqx.filter(model, eqx.is_inexact_array)
        )
        model = eqx.apply_updates(model, updates)

        return model, opt_state, loss

    pbar = tqdm(range(cfg.num_steps), desc=f"Training ({cfg.sampling_method})")

    for step in pbar:
        # Sample coordinates
        if cfg.sampling_method == "uniform":
            train_key, sample_key = jr.split(train_key)
            coords = sample_coordinates_uniform(
                sample_key, cfg.batch_size, cfg.image_size
            )
        elif cfg.sampling_method == "sobol":
            coords = sample_coordinates_sobol(
                cfg.batch_size, cfg.image_size, offset=sobol_offset
            )
            sobol_offset += cfg.batch_size
        else:  # poisson
            train_key, sample_key = jr.split(train_key)
            coords = sample_coordinates_poisson(
                sample_key, cfg.batch_size, cfg.image_size, radius=0.05
            )

        # Get target values
        target_values = get_pixel_values(image, coords)

        # Train step
        model, opt_state, loss = train_step(model, opt_state, coords, target_values)
        losses.append(float(loss))

        # Update progress bar
        pbar.set_postfix({"loss": f"{loss:.6f}"})

        # Compute gradient norms periodically
        if step % cfg.grad_norm_interval == 0:
            print(f"\nComputing metrics at step {step}...")
            grad_norms, test_loss, psnr = compute_gradient_norms(
                model, image, cfg.image_size
            )
            gradient_norms_list.append((step, grad_norms, test_loss, psnr))
            print(f"  Test Loss: {test_loss:.6f}, PSNR: {psnr:.2f} dB")

    return model, losses, gradient_norms_list


def visualize_results(
    image: Float[Array, "H W 3"],
    model_uniform: INR,
    model_poisson: INR,
    losses_uniform: list[float],
    losses_poisson: list[float],
    grad_norms_uniform: list[tuple[int, Float[Array, "H W"], float, float]],
    grad_norms_poisson: list[tuple[int, Float[Array, "H W"], float, float]],
    cfg: Config,
):
    """Create visualization comparing uniform vs poisson sampling"""

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(exist_ok=True)

    # Extract test losses and PSNRs
    steps_uniform = [item[0] for item in grad_norms_uniform]
    test_losses_uniform = [item[2] for item in grad_norms_uniform]
    psnrs_uniform = [item[3] for item in grad_norms_uniform]

    steps_poisson = [item[0] for item in grad_norms_poisson]
    test_losses_poisson = [item[2] for item in grad_norms_poisson]
    psnrs_poisson = [item[3] for item in grad_norms_poisson]

    # 1. Reconstruct images
    coords = create_coordinate_grid(cfg.image_size, cfg.image_size)
    coords_flat = coords.reshape(-1, 2)

    recon_uniform = jax.vmap(model_uniform)(coords_flat)
    recon_uniform = recon_uniform.reshape(cfg.image_size, cfg.image_size, 3)

    recon_poisson = jax.vmap(model_poisson)(coords_flat)
    recon_poisson = recon_poisson.reshape(cfg.image_size, cfg.image_size, 3)

    # 2. Plot reconstructions
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(np.array(image))
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(np.array(recon_uniform))
    axes[1].set_title("Uniform Sampling")
    axes[1].axis("off")

    axes[2].imshow(np.array(recon_poisson))
    axes[2].set_title("Poisson Disk Sampling")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(save_dir / "reconstructions.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Plot loss curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Training loss
    axes[0].plot(losses_uniform, label="Uniform Sampling", alpha=0.7)
    axes[0].plot(losses_poisson, label="Poisson Disk Sampling", alpha=0.7)
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title("Training Loss (on sampled points)")
    axes[0].legend()
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)

    # Test loss
    axes[1].plot(
        steps_uniform,
        test_losses_uniform,
        label="Uniform Sampling",
        marker="o",
        alpha=0.7,
    )
    axes[1].plot(
        steps_poisson,
        test_losses_poisson,
        label="Poisson Disk Sampling",
        marker="s",
        alpha=0.7,
    )
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("MSE Loss")
    axes[1].set_title("Test Loss (on full image)")
    axes[1].legend()
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)

    # PSNR
    axes[2].plot(
        steps_uniform, psnrs_uniform, label="Uniform Sampling", marker="o", alpha=0.7
    )
    axes[2].plot(
        steps_poisson,
        psnrs_poisson,
        label="Poisson Disk Sampling",
        marker="s",
        alpha=0.7,
    )
    axes[2].set_xlabel("Training Step")
    axes[2].set_ylabel("PSNR (dB)")
    axes[2].set_title("PSNR over Training")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Plot gradient norms
    n_snapshots = len(grad_norms_uniform)
    fig, axes = plt.subplots(n_snapshots, 2, figsize=(10, 5 * n_snapshots))

    if n_snapshots == 1:
        axes = axes[None, :]

    for i, (item_u, item_p) in enumerate(zip(grad_norms_uniform, grad_norms_poisson)):
        step_u, gn_u, loss_u, psnr_u = item_u
        step_p, gn_p, loss_p, psnr_p = item_p

        im1 = axes[i, 0].imshow(np.array(gn_u), cmap="hot")
        axes[i, 0].set_title(
            f"Uniform - Step {step_u}\nLoss: {loss_u:.6f}, PSNR: {psnr_u:.2f} dB"
        )
        axes[i, 0].axis("off")
        plt.colorbar(im1, ax=axes[i, 0], fraction=0.046)

        im2 = axes[i, 1].imshow(np.array(gn_p), cmap="hot")
        axes[i, 1].set_title(
            f"Poisson Disk - Step {step_p}\nLoss: {loss_p:.6f}, PSNR: {psnr_p:.2f} dB"
        )
        axes[i, 1].axis("off")
        plt.colorbar(im2, ax=axes[i, 1], fraction=0.046)

    plt.tight_layout()
    plt.savefig(save_dir / "gradient_norms.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nResults saved to {save_dir}/")

    # 5. Print final metrics
    psnr_uniform = -10 * np.log10(
        np.mean((np.array(image) - np.array(recon_uniform)) ** 2)
    )
    psnr_poisson = -10 * np.log10(
        np.mean((np.array(image) - np.array(recon_poisson)) ** 2)
    )

    print(f"\nFinal Results:")
    print(
        f"  Uniform Sampling      - Final Loss: {losses_uniform[-1]:.6f}, PSNR: {psnr_uniform:.2f} dB"
    )
    print(
        f"  Poisson Disk Sampling - Final Loss: {losses_poisson[-1]:.6f}, PSNR: {psnr_poisson:.2f} dB"
    )


def main():
    """Main comparison experiment"""
    print("INR Training Comparison: Uniform vs Poisson Disk Sampling")
    print("=" * 70)

    # Configuration
    base_config = Config(
        num_steps=20000, batch_size=512, grad_norm_interval=1000, lr=1e-3
    )

    print("\nLoading a test image...")
    image = load_test_image(target_size=base_config.image_size)

    print(f"Image shape: {image.shape}")
    # Train with uniform sampling
    print("\n" + "=" * 70)
    print("Training with UNIFORM sampling...")
    print("=" * 70)
    cfg_uniform = dataclasses.replace(base_config, sampling_method="uniform")
    key_uniform = jr.key(0)
    model_uniform, losses_uniform, grad_norms_uniform = train_inr(
        cfg_uniform, image, key_uniform
    )

    # Train with Poisson disk sampling
    print("\n" + "=" * 70)
    print("Training with POISSON DISK sampling...")
    print("=" * 70)
    cfg_poisson = dataclasses.replace(base_config, sampling_method="poisson")
    key_poisson = jr.key(0)
    model_poisson, losses_poisson, grad_norms_poisson = train_inr(
        cfg_poisson, image, key_poisson
    )

    # Visualize results
    print("\n" + "=" * 70)
    print("Creating visualizations...")
    print("=" * 70)
    visualize_results(
        image,
        model_uniform,
        model_poisson,
        losses_uniform,
        losses_poisson,
        grad_norms_uniform,
        grad_norms_poisson,
        base_config,
    )

    print("\n✓ Experiment complete!")


if __name__ == "__main__":
    main()
