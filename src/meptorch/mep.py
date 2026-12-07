from collections.abc import Callable
from typing import Optional

import torch
from scipy.interpolate import CubicSpline


class MEP:
    DEFAULT_TANGENT_NORM_EPS = 1e-8
    DEFAULT_ARCLENGTH_EPS = 1e-8

    def __init__(
        self,
        start: torch.Tensor,
        end: torch.Tensor,
        V: Callable[[torch.Tensor], float],
        num_points: int = 10,
        device: str = "cpu",
        f: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        batch_size: int = 32,  # Batch size for applying f. Only used if f is defined.
    ):
        self.start: torch.Tensor = start  # Shape: (dim,)
        self.end: torch.Tensor = end  # Shape: (dim,)
        self.num_points: int = num_points
        self.string: Optional[torch.Tensor] = None  # Shape: (num_points, dim)
        self.new_string: Optional[torch.Tensor] = None  # Shape: (num_points, dim)
        self.V: Callable[[torch.Tensor], float] = V
        self.verbose: bool = None

        if device == "cuda":
            assert torch.cuda.is_available(), "cuda is not available"
        self.device = torch.device(device)

        if isinstance(f, torch.nn.Module):
            self.f = f.to(device)
            print(
                f"Argument `f` is an instance of `torch.nn.Module` and was automatically moved to device: {self.device}"
            )
        else:
            self.f = f

        self.batch_size: int = batch_size

        assert (
            num_points >= 4
        ), "At least 4 points must be used to initialize the string. See CubicSpline docs."

    def init_string(self):
        """Initialize the string as discrete points in a straight line."""
        alphas = torch.linspace(
            0, 1, self.num_points, device=self.device, dtype=self.start.dtype
        )
        self.string = self.start * (
            1 - alphas.unsqueeze(1)
        ) + self.end * alphas.unsqueeze(1)

    def _compute_tangents(self, method="findiff") -> torch.Tensor:
        """Selects the method used to approximate unit tangent vectors.

        Raises
        ------
        NotImplementedError
            Raised when the value of ``method`` is not a valid method for computing
            the tangents.
        """
        if method == "findiff":
            return self._compute_tangents_finitediff()
        elif method == "cubic":
            return self._compute_tangents_cubic()
        else:
            raise NotImplementedError(f'Method "{method}" is not supported.')

    def _compute_tangents_cubic(self) -> torch.Tensor:
        """Computes the tangents using a cubic spline fit.

        More accurate but slower than the finite differences method.
        Does not support GPU devices.

        Returns
        -------
        tau : torch.Tensor
            Approximated unit tangent vectors. Shape: (num_points, dim)

        Raises
        ------
        NotImplementedError
            Raised when called as it is not yet supported.
        """
        # TODO: Implement
        raise NotImplementedError()

    def _compute_tangents_finitediff(self) -> torch.Tensor:
        """Computes the tangents using the finite differences method.

        Faster but less accurate than cubic splines.
        Each tangent vector is approximated as X_{i+1} - X_{i}.

        Returns
        -------
        tau : torch.Tensor
            Approximated unit tangent vectors. Shape: (num_points, dim)
        """
        tau = torch.zeros_like(self.string)

        tau[0] = self.string[1] - self.string[0]
        tau[-1] = self.string[-1] - self.string[-2]

        for i in range(1, self.num_points - 1):
            tau[i] = self.string[i + 1] - self.string[i - 1]

        # normalise
        tau = tau / (tau.norm(dim=1, keepdim=True) + self.DEFAULT_TANGENT_NORM_EPS)
        return tau

    def _minimize(
        self,
        num_iters: int,
        learning_rate: float,
        fix_init: bool = False,
        maximize: bool = False,
    ) -> None:
        """Perform minimization steps on the hyperplanes perpendicular to the curve.

        Step 1 of the algorithm.
        Minimize the component of the gradient of ``V`` that is normal to the unit
        tangent at each point on the curve.

        Parameters
        ----------
        num_iters : int
            The number of minimization steps to perform.
        fix_init : bool
            If ``True``, the first and last points are not part of the minimization.
        maximize : bool
            If ``True``, the optimization performs maximization.
            This can be useful if, rather than an energy function ``V``, the user has access
            to a probability density function instead.
        """
        tau = self._compute_tangents()
        X_0 = self.string.clone().requires_grad_(True)
        optimizer = torch.optim.SGD(
            params=[X_0], lr=learning_rate, weight_decay=0, momentum=0
        )

        for _ in range(num_iters):
            optimizer.zero_grad()

            if maximize:
                (-1 * self.V(X_0)).sum().backward()
            else:
                self.V(X_0).sum().backward()

            # Efficient dot product between X_0 and tau, since x_0 is (n, m) and tau is (n,)
            X_0.grad -= (X_0.grad * tau).sum(dim=1, keepdim=True) * tau

            if fix_init:
                X_0.grad[0] = 0
                X_0.grad[-1] = 0

            optimizer.step()

        self.new_string = X_0

    def _mix(self, mix_coeff: float):
        """Perform mixing.

        Step 2 of the algorithm.

        Parameters
        ----------
        mix_coeff : float
            The coefficient that determines how aggressive the mixing should be.
        """
        assert (mix_coeff >= 0) and (mix_coeff <= 1), "Mixing coefficient should be between 0 and 1"

        mixed = ((1 - mix_coeff) * self.string) + (mix_coeff * self.new_string)
        self.string = mixed.detach().clone()

    def _reparameterize(self, f: Callable) -> None:
        """Reparameterize the string such that the points are evenly spaced along the string.

        Step 3 of the algorithm.

        Parameters
        ----------
        f : Callable
            The function that maps the discrete points on the string to a different metric space.

        Raises
        ------
        NotImplementedError
            Raised when ``euclidean=True``.
        """
        if f is None:
            Z = self.string
        else:
            # Use the L2 distance of the mapped/decoded structure.
            Z = self._map_with_f(f=f, X=self.string)
            # Output of the mapping needs to be flattened as the N discrete structures with M atoms in 3D space have shape (N, M, 3)
            Z = Z.reshape(Z.shape[0], -1)

        # Compute the distances between each neighboring pair of points
        segment_distances = (Z[1:] - Z[:-1]).norm(dim=1)

        arclengths = torch.cat(
            [torch.zeros(1, device=self.device), torch.cumsum(segment_distances, dim=0)]
        )

        normalised_arclengths = arclengths / (arclengths[-1] + self.DEFAULT_ARCLENGTH_EPS)

        a_tilde = normalised_arclengths.detach().cpu().numpy()
        X = self.string.detach().cpu().numpy()

        try:
            # `a_tilde` is the independent variable
            spline = CubicSpline(a_tilde, X, axis=0)
        except ValueError as e:
            self._log("An exception was caught during reparameterization:")
            self._log(f"  {e}")
            self._log("This can happen if the arclengths are not strictly increasing.")
            self._log("Possible causes:")
            self._log("  - Decoder `f` collapses multiple points to similar locations")
            self._log("  - Segment distances are zero or near-zero")
            self._log("  - Check if `f` behaves as expected in the current region")
            raise

        # Evenly spaced / custom arclengths
        a = torch.linspace(0, 1, self.num_points).cpu().numpy()

        # interpolate
        X_new = spline(a)
        self.string = torch.as_tensor(
            X_new, device=self.device, dtype=self.string.dtype
        )

    def _map_with_f(self, f: Callable, X: torch.Tensor) -> torch.Tensor:
        """Apply the mapping ``f`` to the string to change space.

        This is used by ``self._reparameterize`` when ``self.f`` is defined
        to make the string evenly spaced in a different space defined by ``f``.

        Parameters
        ----------
        X : torch.Tensor
            The discrete points of the string that the mapping will apply on.
            Shape: (num_points, dim)

        Returns
        -------
        Z : torch.Tensor
            The image of ``f`` applied to ``X``. Shape: (num_points, output_dim)

        Notes
        -----
        The mapping ``f`` should be a callable that accepts a batch of points
        and returns their representation in the target space (e.g., a decoder
        mapping from latent space to data space).
        """
        # TODO: considering using the RMSD as the distance metric
        Z_list = []
        batch_size = self.batch_size

        if len(X) <= self.batch_size:
            return f(X)

        for i in range(0, len(X), batch_size):
            Z_batch = f(X[i : i + batch_size])
            Z_list.append(Z_batch)
        return torch.cat(Z_list, dim=0)

    def _log(self, *args, **kwargs):
        """Print only if verbose mode is enabled."""
        if self.verbose:
            print(*args, **kwargs)

    def run(
        self,
        max_iters: int = 1000,
        min_iters: int = 50,
        patience: int = 100,
        tol: float = 1e-4,
        mix_coeff: float = 0.5,
        minimize_steps: int = 10,
        learning_rate: float = 0.001,
        fix_init: bool = True,
        verbose: bool = False,
        maximize: bool = False,
    ) -> dict:
        """
        Run the full string method optimization loop.

        Combines minimization, mixing, and reparameterization steps until
        convergence or maximum iterations is reached.

        Parameters
        ----------
        max_iters : int
            Maximum number of outer iterations to perform.
        min_iters : int
            Minimum number of iterations before checking convergence.
        patience : int
            Number of iterations with no improvement before early stopping.
        tol : float
            Convergence tolerance (based on mean displacement of string points).
        mix_coeff : float
            Mixing coefficient for Step 2 (0 = no mixing, 1 = full update).
        minimize_steps : int
            Number of gradient descent steps per iteration.
        learning_rate : float
            Value to scale the step size with during optimization.
        fix_init : bool
            Whether to fix endpoints during minimization.
        verbose : bool
            Whether to print progress information.

        Returns
        -------
        history : dict
            Contains convergence history:
            - 'iterations': number of iterations run
            - 'converged': whether convergence criterion was met
            - 'displacement': final mean displacement
            - 'displacement_history': list of displacements per iteration
        """
        self.verbose = verbose
        self._log(f"Starting string method optimization with {self.num_points} points")
        self._log(f"max_iters={max_iters}, patience={patience}, tol={tol}")
        self._log("-" * 60)

        displacement_history = []
        best_displacement = float("inf")
        patience_counter = 0
        converged = False

        for iteration in range(max_iters):
            # Store string state before iteration
            string_before = self.string.clone()

            # Steps 1-3
            self._minimize(
                num_iters=minimize_steps,
                learning_rate=learning_rate,
                fix_init=fix_init,
                maximize=maximize,
            )
            self._mix(mix_coeff=mix_coeff)
            self._reparameterize(f=self.f)

            # Compute convergence metric is mean displacement of string points
            displacement = (self.string - string_before).norm(dim=1).mean().item()
            displacement_history.append(displacement)

            # Check for improvement
            if displacement < best_displacement:
                best_displacement = displacement
                patience_counter = 0
            else:
                patience_counter += 1

            if iteration % 10 == 0:
                self._log(f"Iter {iteration:4d} | displacement={displacement:.6f}")

            # Check convergence
            if iteration >= min_iters:
                if displacement < tol:
                    converged = True
                    self._log(
                        f"\nConverged! Displacement {displacement:.6e} < tolerance {tol:.6e}"
                    )
                    break

                if patience_counter >= patience:
                    self._log(
                        f"\nEarly stopping: No improvement for {patience} iterations"
                    )
                    break

        self._log("-" * 60)
        self._log(f"Optimization finished after {iteration + 1} iterations")
        self._log(f"Final displacement: {displacement_history[-1]:.6e}")

        return {
            "iterations": iteration + 1,
            "converged": converged,
            "displacement": displacement_history[-1],
            "displacement_history": displacement_history,
        }


def main():
    pass


if __name__ == "__main__":
    main()
