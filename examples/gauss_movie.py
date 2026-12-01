import os
import torch

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend to prevent opening GUI windows

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import cm
from meptorch import MEP
from mpl_toolkits.mplot3d import Axes3D


def make_V():
    """This is used for demonstration purposes."""
    loc1 = torch.tensor([1, 0], dtype=torch.float32)
    cov1 = torch.tensor([[0.01, 0], [0, 0.01]], dtype=torch.float32)
    gaussian1 = torch.distributions.MultivariateNormal(loc=loc1, covariance_matrix=cov1)

    loc2 = torch.tensor([-1, 0], dtype=torch.float32)
    cov2 = torch.tensor([[0.01, 0], [0, 0.01]], dtype=torch.float32)
    gaussian2 = torch.distributions.MultivariateNormal(loc=loc2, covariance_matrix=cov2)

    loc3 = torch.tensor([0, 0.75], dtype=torch.float32)
    cov3 = torch.tensor([[0.05, 0], [0, 0.05]], dtype=torch.float32)
    gaussian3 = torch.distributions.MultivariateNormal(loc=loc3, covariance_matrix=cov3)

    def V(X: torch.Tensor) -> torch.Tensor:
        lprobs = torch.stack(
            [
                gaussian1.log_prob(X),
                gaussian2.log_prob(X),
                gaussian3.log_prob(X),
            ]
        )  # (3, N)
        return -torch.logsumexp(lprobs, dim=0)  # F / (k_B T), shape (N,)

    return V


def main():
    plots_dir = Path('plots')
    plots_dir.mkdir(parents=True, exist_ok=True)

    # V is any differentiable function that is compatible with torch's .backward()
    V = make_V()

    xs = torch.linspace(-2.5, 2.5, 30)
    ys = torch.linspace(-2, 2, 30)
    X, Y = torch.meshgrid(xs, ys, indexing='xy')
    points = torch.stack([X, Y], dim=-1)

    device = 'cpu'
    point_a = torch.tensor([-1, -0.75], device=device)
    point_b = torch.tensor([1, -0.75], device=device)

    # F is only used for visualization purposes
    F = V(points)

    # MEP Usage
    mep = MEP(start=point_a, end=point_b, V=V, num_points=10)

    # Initialize the string once
    mep.init_string()

    # Here the loop is created only for the purposes of creating a GIF
    for i in range(60):
        # Run optimization
        mep.run(
            max_iters=1,
            min_iters=1,
            patience=1,
            tol=1e-4,
            mix_coeff=0.5,
            minimize_steps=5,
            verbose=False,
        )

        plt.figure(figsize=(5, 4))

        contour = plt.contourf(
            X.numpy(), Y.numpy(), F.numpy(), levels=60, extend='both'
        )
        cbar = plt.colorbar(contour, label='Free Energy')
        cbar.ax.yaxis.label.set_size(8)  # Set label font size (default is ~12)
        cbar.set_ticks([])

        plt.scatter(
            point_a[0],
            point_a[1],
            marker='*',
            s=120,
            color='orange',
            edgecolors='black',
            linewidths=0.1,
        )
        plt.scatter(
            point_b[0],
            point_b[1],
            marker='*',
            s=120,
            color='red',
            edgecolors='black',
            linewidths=0.1,
        )

        plt.xlabel('Reaction Coordinate 1', fontsize=8)
        plt.ylabel('Reaction Coordinate 2', fontsize=8)
        plt.xticks([])
        plt.yticks([])
        plt.title('Minimum Energy Path Optimization', fontsize=10, pad=3)
        plt.plot(mep.string[:, 0].detach().cpu(), mep.string[:, 1].detach().cpu(), marker="x", color='white', linewidth=1.5, alpha=0.8)
        plt.savefig(f'plots/mep_path_{i:02d}.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
