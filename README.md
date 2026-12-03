# meptorch

**PyTorch-native string method implementation for finding minimum energy paths.**

[![Python Version](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg?logo=pytorch)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Overview

`meptorch` implements the **string method** for finding minimum energy paths (MEPs) between two states on a potential energy surface. Built entirely with PyTorch, it supports:

- 🚀 **GPU acceleration\*** - Leverage CUDA for faster computations (minimization step)
- 🔧 **Automatic differentiation** - Works with any differentiable potential function
- 📈 **Convergence monitoring** - Built-in convergence criteria and early stopping
- 🎨 **Visualization** - Example scripts for generating publication-quality figures

\* *Note: The reparameterization step uses SciPy's CubicSpline which requires CPU operations. Tensors are automatically moved to CPU during this step.*

 ## Demo

![Minimum Energy Path Optimization](examples/plots/output.gif)

*Visualization of the string method converging to the minimum energy path on a multi-well potential surface.*

*To generate this animation yourself:*

```bash
cd examples
bash movie.sh
```

## Installation


```bash
conda env create -f environment.yml
conda activate meptorch
pip install .
```

### Requirements

- Python >= 3.11
- PyTorch >= 2.1
- SciPy >= 1.11

## Quick Start

```python
import torch
from meptorch import MEP

# Define your potential energy function (must be differentiable)
def V(X: torch.Tensor) -> torch.Tensor:
    # Example: Double well potential
    return X[:, 0]**4 - 2*X[:, 0]**2 + X[:, 1]**2

# Define start and end points
start = torch.tensor([-1.0, 0.0])
end = torch.tensor([1.0, 0.0])

# Initialize MEP optimizer
mep = MEP(start=start, end=end, V=V, num_points=10)
mep.init_string()

# Run optimization
results = mep.run(
    max_iters=500,
    tol=1e-4,
    verbose=True
)

# Access the optimized path
path = mep.string  # Shape: (num_points, dim)
```

## API Reference

### `MEP` Class

#### Initialization

```python
MEP(
    start: torch.Tensor,      # Start point (dim,)
    end: torch.Tensor,        # End point (dim,)
    V: Callable,              # Potential energy function
    num_points: int = 10      # Number of discrete points on the string
    device: str = 'cpu'       # Device
)
```

#### Key Methods

| Method | Description |
|--------|-------------|
| `init_string()` | Initialize string as straight line between start and end |
| `run(**kwargs)` | Run full optimization loop with convergence monitoring |

#### `run()` Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_iters` | int | 1000 | Maximum optimization iterations |
| `min_iters` | int | 50 | Minimum iterations before convergence check |
| `patience` | int | 100 | Iterations without improvement before early stopping |
| `tol` | float | 1e-4 | Convergence tolerance |
| `mix_coeff` | float | 0.5 | Mixing coefficient (0-1) |
| `minimize_steps` | int | 10 | Gradient descent steps per iteration |
| `learning_rate` | float | 0.001 | Gradient descent step size
| `fix_init` | bool | True | Fix endpoints during minimization |
| `verbose` | bool | False | Print progress information |
| `maximize` | bool | False | Maximize instead of minimize

## Algorithm

The string method works in three alternating steps:

1. **Minimization** - Points move perpendicular to the string to reduce energy
2. **Mixing** - Blend old and new string positions for stability
3. **Reparameterization** - Redistribute points evenly along the curve

This process repeats until convergence or maximum iterations.

## Examples

See the [`examples/`](examples/) directory for a working example:

- [`gauss_movie.py`](examples/gauss_movie.py) - Generate MEP frames on Gaussian potential
- [`mep_with_decoder.py`](examples/mep_with_decoder.py) - Generate MEP with even spacing in a different metric space
- [`movie.sh`](examples/movie.sh) - Script to convert frames to GIF

## Project Structure

```
meptorch/
├── src/meptorch/
│   ├── __init__.py
│   └── mep.py                # Core MEP implementation
├── examples/
│   ├── gauss_movie.py        # Visualization example
|   ├── mep_with_decoder.py   # Other metric space example
│   └── movie.sh              # GIF generation script
├── pyproject.toml
├── environment.yml
└── README.md
```

## Acknowledgments

- The string method was originally developed by [Weinan E et al.](https://doi.org/10.1103/PhysRevB.66.052301)
- The implementation is based on  a modified variant by [Amit Samanta, Weinan E](https://arxiv.org/abs/1009.5612)
- Built with [PyTorch](https://pytorch.org/) and [SciPy](https://scipy.org/)


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
