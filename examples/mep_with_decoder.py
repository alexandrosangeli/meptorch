import os
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend to prevent opening GUI windows

from pathlib import Path
import matplotlib.pyplot as plt
from meptorch import MEP


class Decoder(nn.Module):
    """Simple decoder neural network for demonstration.
    
    Maps from latent space to data space. In this example, we use a 2D latent
    space and 2D data space for visualization purposes.
    
    In real applications, this could be a VAE decoder mapping from a low-dimensional
    latent space to high-dimensional data space (e.g., images, molecular structures).
    """
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def make_double_well_potential():
    """Create a basic double-well potential in 2D.
    
    Returns
    -------
    V : Callable
        Potential function that takes a tensor of shape (N, 2) and returns
        energy values of shape (N,).
    """
    def V(X: torch.Tensor) -> torch.Tensor:
        """Double-well potential: V(x,y) = (x^2 - 1)^2 + y^2
        
        Has minima at (-1, 0) and (1, 0), with a barrier at (0, 0).
        """
        x = X[..., 0]
        y = X[..., 1]
        return (x**2 - 1)**2 + y**2
    
    return V


def main():
    # Create output directory
    plots_dir = Path('plots')
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Define potential
    V = make_double_well_potential()
    
    # Define start and end points (the two wells)
    point_a = torch.tensor([-1.0, 1.0], device=device, dtype=torch.float32)
    point_b = torch.tensor([1.0, -1.0], device=device, dtype=torch.float32)
    
    # Create grid for visualization
    xs = torch.linspace(-2, 2, 100)
    ys = torch.linspace(-2, 2, 100)
    X, Y = torch.meshgrid(xs, ys, indexing='xy')
    grid_points = torch.stack([X.flatten(), Y.flatten()], dim=-1)
    
    # Evaluate potential on grid (for visualization)
    with torch.no_grad():
        F = V(grid_points).reshape(X.shape)
    
    # Create decoder (optional - for reparameterization in decoded space)
    # In this example, latent dim = 2, data dim = 2 (for visualization)
    decoder = Decoder(input_dim=2, output_dim=4).to(device)
    
    # Initialize decoder weights (for reproducible demo)
    torch.manual_seed(42)
    decoder.network.apply(
        lambda m: nn.init.xavier_uniform_(m.weight) if hasattr(m, 'weight') else None
    )
    
    # Create MEP object with decoder
    mep = MEP(
        start=point_a, 
        end=point_b, 
        V=V, 
        num_points=15, 
        device=device,
        f=decoder,      # Decoder for reparameterization in decoded space
        batch_size=32
    )
    
    # Initialize the string
    mep.init_string()
    
    # Run optimization
    history = mep.run(
        max_iters=300,
        min_iters=30,
        patience=100,
        tol=1e-4,
        mix_coeff=0.5,
        minimize_steps=5,
        fix_init=True,
        verbose=True,
    )
    
    plt.figure(figsize=(8, 6))
    
    # Plot potential contour
    contour = plt.contourf(
        X.numpy(), Y.numpy(), F.numpy(), 
        levels=60, cmap='viridis', alpha=0.8
    )
    cbar = plt.colorbar(contour, label='Potential Energy')
    cbar.ax.yaxis.label.set_size(10)
    
    # Plot start and end points
    plt.scatter(
        point_a[0].item(), point_a[1].item(),
        marker='*', s=150, color='orange', 
        edgecolors='black', linewidths=1, label='Start'
    )
    plt.scatter(
        point_b[0].item(), point_b[1].item(),
        marker='*', s=150, color='red', 
        edgecolors='black', linewidths=1, label='End'
    )
    
    # Plot MEP string
    string_np = mep.string.detach().cpu().numpy()
    plt.plot(
        string_np[:, 0], string_np[:, 1], 
        'w-o', linewidth=2, markersize=6, 
        alpha=0.8, label='MEP Path'
    )
    
    plt.xlabel('Reaction Coordinate 1', fontsize=12)
    plt.ylabel('Reaction Coordinate 2', fontsize=12)
    plt.title('Minimum Energy Path with Decoder Reparameterization', fontsize=14, pad=10)
    plt.legend(loc='best')
    plt.tight_layout()
    
    # Save figure
    save_path = plots_dir / 'mep_with_decoder.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to: {save_path}")


if __name__ == '__main__':
    main()