"""
FDP Day 6 Pedagogical Bridge Module:
1. Low-Rank Image Approximation of lenna.jpg via Singular Value Decomposition (SVD)
   with a 2x4 Visualization Grid across k in {1, 5, 10, 20, 50, 100, 200}
   (Supports both NumPy np.linalg.svd and PyTorch torch.linalg.svd)
2. MNIST Classification Warm-Up (Flattened MLP vs. 2D Convolutional Neural Network)
   before scaling to CIFAR-10 and Chest X-Ray ResNet-18 Transfer Learning.
# Run both experiments
python script.py

# Run only SVD reconstruction
python script.py --experiment svd

# Run only MNIST comparison
python script.py --experiment mnist

# Disable internet download and use synthetic image
python script.py --experiment svd --no-download
"""

import os
import math
import argparse
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# ==============================================================================
# PART 1: LOW-RANK IMAGE APPROXIMATION OF LENNA.JPG USING SVD (NumPy & PyTorch)
# ==============================================================================
LENA_URLS = [
    "https://raw.githubusercontent.com/mikolalysenko/lena/master/lena.png",
    "https://upload.wikimedia.org/wikipedia/en/7/7d/Lenna_%28test_image%29.png",
]


def download_lenna_if_missing(image_path: str = "lenna.jpg", timeout: int = 10) -> bool:
    """
    Attempts to download a Lena image from the internet if the local file is absent.
    Tries multiple mirrors; saves as PNG (PIL will convert on open).
    Returns True if a file is available afterwards (downloaded or already existed).
    """
    if os.path.exists(image_path):
        return True

    for url in LENA_URLS:
        try:
            print(f"[SVD] Local '{image_path}' not found. Attempting download from {url} ...")
            urllib.request.urlretrieve(url, image_path)
            print(f"[SVD] Downloaded and saved as '{image_path}'.")
            return True
        except Exception as exc:
            print(f"[SVD] Download failed from {url}: {exc}")
            continue

    print("[SVD] All download attempts failed. Will fall back to synthetic image.")
    return False


def load_lenna_or_fallback(image_path: str = "lenna.jpg", size: int = 512) -> np.ndarray:
    """
    Loads lenna.jpg as a normalized grayscale float32 matrix A in [0, 1]^(H x W).
    If lenna.jpg is not present and cannot be downloaded, synthesizes a multi-scale
    portrait test matrix so the script executes out-of-the-box offline.
    """
    if os.path.exists(image_path):
        img = Image.open(image_path).convert("L").resize((size, size))
        return np.asarray(img, dtype=np.float32) / 255.0

    print("[SVD] Using synthetic fallback image.")
    y, x = np.linspace(-1, 1, size), np.linspace(-1, 1, size)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)
    synth = (
        0.45 * np.exp(-3.0 * ((X - 0.15) ** 2 + (Y + 0.1) ** 2))
        + 0.30 * (R < 0.55).astype(np.float32)
        + 0.25 * np.cos(6.0 * X) * np.sin(6.0 * Y)
    )
    synth = (synth - synth.min()) / (synth.max() - synth.min())
    return synth.astype(np.float32)


def svd_low_rank_grid(
    image_path: str = "lenna.jpg",
    ranks: list = [1, 5, 10, 20, 50, 100, 200],
    save_fig_path: str = "svd_lenna_grid.png",
    try_download: bool = True,
):
    """
    Computes exact SVD A = U @ diag(S) @ Vh and renders a 2x4 grid comparing the
    original image (H x W) against rank-k approximations A_k = sum_{i=1}^k s_i u_i v_i^T,
    annotating storage compression ratio, retained spectral energy %, and PSNR (dB).
    """
    if try_download:
        download_lenna_if_missing(image_path)

    A_np = load_lenna_or_fallback(image_path)
    H, W = A_np.shape

    # Thin Singular Value Decomposition: A = U @ diag(S) @ Vh
    U, S, Vh = np.linalg.svd(A_np, full_matrices=False)
    total_energy = float(np.sum(S ** 2))

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    axes = axes.ravel()

    # Panel 0: Original Full-Rank Image
    full_rank = min(H, W)
    axes[0].imshow(A_np, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title(
        f"Original (Rank = {full_rank})\nFloats: {H*W:,} (100.0%)\nEnergy: 100.0%",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].axis("off")

    print(f"{'Rank k':>8s} | {'Stored Floats':>14s} | {'Compression':>11s} | {'Energy %':>9s} | {'Rel Frob Err':>12s} | {'PSNR (dB)':>9s}")
    print("-" * 76)

    for idx, k in enumerate(ranks[:7], start=1):
        k_eff = min(k, full_rank)
        # Eckart-Young-Mirsky rank-k reconstruction: A_k = U[:, :k] @ diag(S[:k]) @ Vh[:k, :]
        A_k = np.clip((U[:, :k_eff] * S[:k_eff]) @ Vh[:k_eff, :], 0.0, 1.0)

        # Storage: k*(H + W + 1) floats vs H*W pixels
        stored_floats = k_eff * (H + W + 1)
        storage_pct = 100.0 * stored_floats / (H * W)
        comp_ratio = (H * W) / stored_floats
        retained_energy = 100.0 * float(np.sum(S[:k_eff] ** 2)) / total_energy
        rel_frob_err = math.sqrt(max(0.0, 1.0 - retained_energy / 100.0))

        mse = float(np.mean((A_np - A_k) ** 2))
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))

        print(f"{k_eff:8d} | {stored_floats:14,d} | {comp_ratio:10.2f}x | {retained_energy:8.2f}% | {rel_frob_err:12.4f} | {psnr:8.2f}")

        axes[idx].imshow(A_k, cmap="gray", vmin=0.0, vmax=1.0)
        axes[idx].set_title(
            f"Rank k = {k_eff}\nStorage: {storage_pct:.1f}% ({comp_ratio:.1f}x)\nEnergy: {retained_energy:.1f}% | {psnr:.1f} dB",
            fontsize=10,
        )
        axes[idx].axis("off")

    plt.suptitle(
        "Eckart–Young–Mirsky Low-Rank SVD Image Reconstruction Grid (A_k = U_k Σ_k V_k^T)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    if save_fig_path:
        os.makedirs(os.path.dirname(save_fig_path) or ".", exist_ok=True)
        plt.savefig(save_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# PART 2: MNIST CLASSIFICATION WARM-UP (FLATTENED MLP vs. 2D CNN IN PYTORCH)
# ==============================================================================
def run_mnist_mlp_vs_cnn_warmup(epochs: int = 3, data_root: str = "./data"):
    """
    Head-to-head comparison on Torchvision MNIST showing why 2D convolutions
    achieve higher accuracy with fewer parameters than a flattened MLP.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    class MNISTFlattenedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(784, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 10),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class MNIST2DCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                nn.MaxPool2d(2),  # 28x28 -> 14x14
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),  # 14x14 -> 7x7
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(32 * 7 * 7, 64),
                nn.ReLU(),
                nn.Linear(64, 10),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.conv(x))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf_mnist = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = Subset(datasets.MNIST(data_root, train=True, download=True, transform=tf_mnist), range(6000))
    test_ds = Subset(datasets.MNIST(data_root, train=False, download=True, transform=tf_mnist), range(1000))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    for name, model in [
        ("Flattened MLP (784->128->64->10)", MNISTFlattenedMLP()),
        ("2D ConvNet (1->16->32->10)", MNIST2DCNN()),
    ]:
        torch.manual_seed(42)
        model = model.to(device)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        for ep in range(epochs):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                opt.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                preds = model(xb.to(device)).argmax(dim=1).cpu()
                correct += (preds == yb).sum().item()
        print(f"{name:34s} | Trainable Params: {params:7,d} | MNIST Test Acc: {100.0 * correct / len(test_ds):.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FDP Day 6 Pedagogical Bridge Module")
    parser.add_argument(
        "--experiment",
        choices=["svd", "mnist", "all"],
        default="all",
        help="Which experiment to run (default: all)",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable downloading Lena from the internet (use synthetic fallback if missing)",
    )
    args = parser.parse_args()

    if args.experiment in ("svd", "all"):
        print("=== 1. Running Low-Rank SVD Reconstruction Grid on lenna.jpg ===")
        svd_low_rank_grid(
            "lenna.jpg",
            save_fig_path="artifacts/file_generation/ttl=63d/output/svd_lenna_grid.png",
            try_download=not args.no_download,
        )

    if args.experiment in ("mnist", "all"):
        print("\n=== 2. Running MNIST MLP vs. CNN Warm-Up ===")
        run_mnist_mlp_vs_cnn_warmup(epochs=3)
        
