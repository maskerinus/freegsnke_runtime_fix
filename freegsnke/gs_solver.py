"""
Defines a base class for all solvers for the GS equation, as well as some
specific subclasses.

Copyright 2026 Tomas Rubio Cruz, Ubaid Qadri

This file is part of FreeGSNKE.

FreeGSNKE is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

FreeGSNKE is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with FreeGSNKE. If not, see <http://www.gnu.org/licenses/>.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod

import numpy as np
from scipy.fft import dst
from scipy.linalg import solve_banded
from scipy.sparse import csr_matrix, identity, kron
from scipy.sparse.linalg import factorized

from .gradshafranov import GSsparse, GSsparse4thOrder

try:
    from numba import njit
except ImportError:  # pragma: no cover

    def njit(*args: object, **kwargs: object):
        """
        Return a no-op decorator used when numba is not installed.

        Parameters
        ----------
        *args : object
            Ignored positional arguments (as for ``numba.njit``).
        **kwargs : object
            Ignored keyword arguments (as for ``numba.njit``).

        Returns
        -------
        Callable
            A decorator that returns the decorated function unchanged.
        """
        return lambda f: f


class GSSolver(ABC):
    """
    Parent class for all GS solvers. Enforces the definition of a solve method and its use
    when calling the solver directly, as well as ensuring that the solution from call is
    in the right shape.

    In addition to the abstract methods below, all instances should initialize `self.dimensions`,
    the dimensions of the grid where the discrete problem is solved.
    """

    # TODO: __call__ and solve receive xi as an argument, despite it not being necessary
    # for most solvers. Should consider ways to modify how this argument is handled.

    @abstractmethod
    def __init__(
        self,
        R: np.ndarray,
        Z: np.ndarray,
        *,
        order: int = 2,
        dtype: type | np.dtype = np.float64,
    ) -> None:
        """
        Recommended initialization signature for subclasses.

        Parameters
        ----------
        R : np.ndarray
            Grid of shape (nr, nz) with the radius of each point in the domain.
        Z : np.ndarray
            Grid of shape (nr, nz) with the height of each point in the domain.
        order : int, optional
            Order of the finite difference approximation to the GS operator.
        dtype : type or np.dtype, optional
            Datatype to use, per numpy conventions.
        """
        pass

    def __call__(self, xi: np.ndarray, rhs: np.ndarray, **kwargs: object) -> np.ndarray:
        """
        Calls the solver and returns the solution in the shape of the given rhs.

        Parameters
        ----------
        xi : np.ndarray
            Initial guess (may be unused by the solver).
        rhs : np.ndarray
            Right-hand side of the GS equation, of shape `self.dimensions`.
        **kwargs : object
            Passed on to `solve`.

        Returns
        -------
        np.ndarray
            Solution psi, with the shape of rhs.

        Raises
        ------
        ValueError
            If the shape of rhs does not match the grid of the solver.
        """

        if rhs.shape != self.dimensions:
            raise ValueError(
                f"shape mismatch: rhs shape {rhs.shape} does not match solver grid shape {self.dimensions}"
            )

        psi = self.solve(xi, rhs, **kwargs)
        return psi.reshape(rhs.shape)

    @abstractmethod
    def solve(self, xi: np.ndarray, rhs: np.ndarray, **kwargs: object) -> np.ndarray:
        """
        Solve the GS equation for the given rhs and return psi.

        The result may be flattened; `__call__` restores the shape.

        Parameters
        ----------
        xi : np.ndarray
            Initial guess (may be unused by the solver).
        rhs : np.ndarray
            Right-hand side of the GS equation.
        **kwargs : object
            Solver-specific options.

        Returns
        -------
        np.ndarray
            Solution psi.
        """
        pass


class GSLUSolver(GSSolver):
    """
    Sparse-LU solver for the Grad-Shafranov equation on a rectangular (R,Z) grid with
    equally spaced points. Solves:

    (d^2/dR^2 + d^2/dZ^2 - (1/R)*d/dR) ψ = -μ_0 R J_{phi}(ψ),

    with the Dirichlet (free-)boundary conditions applied.

    Instances are called as `solver(xi, rhs)` (see `GSSolver`); the solution has the
    shape of `rhs`.

    """

    def __init__(
        self,
        R: np.ndarray,
        Z: np.ndarray,
        *,
        order: int = 4,
        dtype: type | np.dtype = np.float64,
    ) -> None:
        """
        Initialize the solver with the given setup. R and Z define the grid (domain size and resolution).

        Parameters
        ----------
        R : np.ndarray
            Grid of shape (nr, nz) with the radius of each point.
        Z : np.ndarray
            Grid of shape (nr, nz) with the height of each point.
        order : int, optional
            Order of the finite difference approximation to the GS operator (2 or 4).
        dtype : type or np.dtype, optional
            Datatype to use, per numpy conventions.

        Raises
        ------
        ValueError
            If R and Z have different shapes, or `order` is not 2 or 4.
        """

        if R.shape != Z.shape:
            raise ValueError(
                f"shape mismatch: Shapes of radial grid ({R.shape}) and longitudinal grid ({Z.shape}) do not match"
            )

        Rmin = float(R[0, 0])
        Rmax = float(R[-1, 0])
        Zmin = float(Z[0, 0])
        Zmax = float(Z[0, -1])

        operator = None

        if order == 2:
            operator = GSsparse(Rmin, Rmax, Zmin, Zmax, dtype=dtype)
        elif order == 4:
            operator = GSsparse4thOrder(Rmin, Rmax, Zmin, Zmax, dtype=dtype)
        else:
            raise ValueError(
                f"Cannot create sparse GS operator of order {order}. Only 2 or 4 supported."
            )

        self.dtype = dtype
        self.order = order
        nx, ny = R.shape
        self.dimensions = (nx, ny)

        operator_matrix = operator.discretize(nx, ny, format="csc")
        self.solver = factorized(operator_matrix)

    def solve(self, xi: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """
        Solves the Grad-Shafranov equation with the given rhs.

        Parameters
        ----------
        xi : np.ndarray
            Unused, present for cross-compatibility with other solvers.
        rhs : np.ndarray
            Right-hand side of the GS equation (f), of shape (nr, nz).

        Returns
        -------
        np.ndarray
            Flattened psi obtained for the given rhs, of length nr * nz.

        """

        return self.solver(rhs.reshape(-1))


class GSDSTSolver(GSSolver):
    """
    Discrete Sine Transform (DST) based solver for the Grad-Shafranov equation on a rectangular (R,Z) grid with
    equally spaced points. Solves:

    (d^2/dR^2 + d^2/dZ^2 - (1/R)*d/dR) ψ = -μ_0 R J_{phi}(ψ),

    with the Dirichlet (free-)boundary conditions applied.

    Instances are called as `solver(xi, rhs)` (see `GSSolver`); the solution has the
    shape of `rhs`.

    """

    order = 2

    def __init__(
        self,
        R: np.ndarray,
        Z: np.ndarray,
        *,
        order: int = 2,
        dtype: type | np.dtype = np.float64,
    ) -> None:
        """
        Initialize the solver with the given setup. R and Z define the grid (domain size and resolution).

        Parameters
        ----------
        R : np.ndarray
            Grid of shape (nr, nz) with the radius of each point.
        Z : np.ndarray
            Grid of shape (nr, nz) with the height of each point.
        order : int, optional
            Ignored, as the DST solver is always second order. A warning is issued if a
            different value is given.
        dtype : type or np.dtype, optional
            Datatype to use, per numpy conventions.

        Raises
        ------
        ValueError
            If R and Z have different shapes, or the grid has fewer than 3 points in R or Z.
        """

        if R.shape != Z.shape:
            raise ValueError(
                f"shape mismatch: Shapes of radial grid ({R.shape}) and longitudinal grid ({Z.shape}) do not match"
            )
        if order != 2:
            warnings.warn("DST solver only supports order 2. Provided value ignored.")

        self.Rmin = float(R[0, 0])
        self.Rmax = float(R[-1, 0])
        self.Zmin = float(Z[0, 0])
        self.Zmax = float(Z[0, -1])
        self.R = np.ascontiguousarray(R, dtype=dtype)
        self.Z = np.ascontiguousarray(Z, dtype=dtype)

        self.dimensions = self.R.shape
        self.dtype = dtype

        # Uniform spacings (assumed)
        self.dR = float(R[1, 0] - R[0, 0])
        self.dZ = float(Z[0, 1] - Z[0, 0])

        # Precompute batch tridiagonal diagonals and Z-eigenvalues
        self.__init_radial_operator()

    def _dst1(self, x: np.ndarray) -> np.ndarray:
        """
        Apply an orthonormal DST-I along the last axis.

        The transform is its own inverse.

        Parameters
        ----------
        x : np.ndarray
            Array to transform.

        Returns
        -------
        np.ndarray
            Transformed array, same shape as `x`.
        """
        return dst(x, type=1, axis=-1, norm="ortho")

    def __init_radial_operator(self) -> None:
        """
        Initialize the FD operator for the radial component of the Grad-Shafranov operator.

        Builds d2/dR2 - (1/R)d/dR in scipy banded format and stores it as
        `self.ab_template`, along with the Z eigenvalues `self.mu`.

        Raises
        ------
        ValueError
            If the grid has fewer than 3 points in Z or in R.
        """

        R = self.R[:, 0]  # vector of R values (not grid)
        nr, nz = self.R.shape
        Nint = nz - 2

        if Nint < 1:
            raise ValueError(
                f"Need at least 3 Z points to have an interior. Current number: {nz}"
            )
        elif nr < 3:
            raise ValueError(
                f"Need at least 3 R points for the discretization scheme. Current number: {nr}"
            )

        # Z eigenvalues mu_m > 0 for Dirichlet interior FD Laplacian

        m = np.arange(1, Nint + 1, dtype=self.dtype)  # Fourier modes

        self.mu = (2.0 / self.dZ**2) * (1.0 - np.cos(m * np.pi / (Nint + 1)))

        # R-direction FD operator for (d2/dR2 - (1/R)d/dR)

        invdR2 = 1.0 / self.dR**2

        # Diagonal (x_i)
        main = np.full(nr, -2.0 * invdR2, dtype=self.dtype)

        # Lower diagonal ( x_(i-1) )
        sub = invdR2 + 1.0 / (2.0 * R[1:] * self.dR)

        # Upper diagonal ( x_(i+1) )
        sup = invdR2 - 1.0 / (2.0 * R[:-1] * self.dR)

        # Impose Dirichlet at R boundaries by fixing rows:
        # main[0] = 1, main[-1] = 1, and ensure no coupling outside:
        main[0] = 1.0
        main[-1] = 1.0
        sub[-1] = 0.0  # nothing below last row
        sup[0] = 0.0  # nothing above first row

        # scipy-format banded matrix (template)
        ab = np.zeros((3, nr), dtype=self.dtype)
        ab[0, 1:] = sup[:]  # upper diag (length nr-1)
        ab[1, :] = main[:]  # main diag (length nr)
        ab[2, :-1] = sub[:]  # lower diag (length nr-1)

        self.ab_template = ab

    def solve(self, xi: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """
        Solves the Grad-Shafranov equation with the given rhs.

        Parameters
        ----------
        xi : np.ndarray
            Unused, present for cross-compatibility with other solvers.
        rhs : np.ndarray
            Right-hand side of the GS equation (f), of shape (nr, nz).

        Returns
        -------
        np.ndarray
            Flattened psi obtained for the given rhs, of length nr * nz.

        """

        # Build "g": linear function in Z that matches Z boundary values (given rhs)
        phi0 = rhs[:, 0]  # psi at Z=Zmin
        phiL = rhs[:, -1]  # psi at Z=Zmax
        zfrac = (self.Z - self.Zmin) / (self.Zmax - self.Zmin)
        g = phi0[:, None] + (phiL - phi0)[:, None] * zfrac  # shape (nr, nz)

        # Compute Δ*g with centered scheme
        g_RR = np.zeros_like(g)
        g_RR[1:-1, :] = (g[:-2, :] - 2.0 * g[1:-1, :] + g[2:, :]) / self.dR**2

        g_ZZ = np.zeros_like(g)
        g_ZZ[:, 1:-1] = (g[:, :-2] - 2.0 * g[:, 1:-1] + g[:, 2:]) / self.dZ**2

        iR = 1.0 / (2.0 * self.R * self.dR)
        iRgR = np.zeros_like(g)
        iRgR[1:-1, :] = iR[1:-1, :] * (g[2:, :] - g[:-2, :])  # iRgR = (1/R)*∂g/∂R

        Delta_g = g_RR + g_ZZ - iRgR

        # Modified RHS for w: Δ* w = f - Δ* g, with w = 0 at Z boundaries
        F = rhs - Delta_g
        F_int = F[:, 1:-1]  # (view of) Z-interior

        # DST-I along Z (interior only). For type-1 + ortho, inverse == forward.
        F_hat = self._dst1(F_int)  # shape (nr, Nint)

        # Transform R-boundary values for w
        w_b0_hat = self._dst1((rhs[0, 1:-1] - g[0, 1:-1]))  # (Nint,)
        w_bL_hat = self._dst1((rhs[-1, 1:-1] - g[-1, 1:-1]))  # (Nint,)

        # Instead of a single RHS for the full 2D domain, we end up with a set of 1D RHS's, one for
        # each interior Z-point (each Z-mode). Insert transformed R dimension bc into the RHS
        rhs_batch = F_hat.T.copy()  # transpose so that rows correspond to each Z-mode
        rhs_batch[:, 0] = w_b0_hat
        rhs_batch[:, -1] = w_bL_hat

        Nint = rhs_batch.shape[0]

        # Solve banded system for each Z-mode: (D_RR - (1/R)D_R - mu_m * I) w_hat_m = rhs_m

        w_hat_modes = np.empty_like(rhs_batch)  # (Nint, nr)

        for k in range(Nint):
            mu_k = self.mu[k]
            ab = self.ab_template.copy()
            # Shift main diagonal (ab row 1) by -mu_k (Z-separation term)
            ab[1, 1:-1] -= mu_k
            # Solve A_k * x_k = rhs_batch[k]
            w_hat_modes[k] = solve_banded((1, 1), ab, rhs_batch[k])

        # Inverse DST (same as forward) to reconstruct w on Z interior
        w_hat_int = w_hat_modes.T  # (nr, Nint)
        w_int = self._dst1(w_hat_int)

        # Assemble full w with zeros at Z boundaries
        w = np.zeros_like(rhs)
        w[:, 1:-1] = w_int

        psi = g + w
        return psi.reshape(-1)


@njit(cache=True)
def _band_lu_batch(
    band: np.ndarray, shifts: np.ndarray, kl: int, ku: int
) -> np.ndarray:
    """
    LU factorisations (no pivoting) of ``A + shift_k * I`` for every shift,
    where ``A`` is a banded matrix in band storage.

    Parameters
    ----------
    band : np.ndarray
        Band storage of A, shape (n, kl + ku + 1): ``band[i, kl + d] = A[i, i + d]``.
    shifts : np.ndarray
        Diagonal shifts, shape (m,).
    kl, ku : int
        Number of sub- and super-diagonals.

    Returns
    -------
    np.ndarray
        Shape (m, n, kl + ku + 1): unit lower factor below the diagonal and
        upper factor on and above it, in the same band storage.
    """
    m = shifts.shape[0]
    n = band.shape[0]
    out = np.empty((m, n, kl + ku + 1))
    for k in range(m):
        a = out[k]
        a[:, :] = band
        for i in range(n):
            a[i, kl] += shifts[k]
        for j in range(n):
            piv = a[j, kl]
            for i in range(j + 1, min(n, j + kl + 1)):
                lij = a[i, kl + j - i] / piv
                a[i, kl + j - i] = lij
                for c in range(j + 1, min(n, j + ku + 1)):
                    a[i, kl + c - i] -= lij * a[j, kl + c - j]
    return out


@njit(cache=True)
def _band_solve_batch(lu: np.ndarray, kl: int, ku: int, y: np.ndarray) -> None:
    """
    Solve, in place, the banded systems factorised by `_band_lu_batch`:
    ``y[k]`` is overwritten with the solution of system k.

    Parameters
    ----------
    lu : np.ndarray
        Factors from `_band_lu_batch`, shape (m, n, kl + ku + 1).
    kl, ku : int
        Number of sub- and super-diagonals.
    y : np.ndarray
        Right-hand sides, shape (m, n); overwritten with the solutions.
    """
    m, n = y.shape
    for k in range(m):
        a = lu[k]
        b = y[k]
        for i in range(n):
            s = b[i]
            for d in range(1, kl + 1):
                if i - d >= 0:
                    s -= a[i, kl - d] * b[i - d]
            b[i] = s
        for i in range(n - 1, -1, -1):
            s = b[i]
            for d in range(1, ku + 1):
                if i + d < n:
                    s -= a[i, kl + d] * b[i + d]
            b[i] = s / a[i, kl]


class GSSeparableSolver(GSSolver):
    """
    Exact fast solver for the sparse GS operator (same discrete system as
    `GSLUSolver`), using the separability of the operator.

    On the interior nodes the finite-difference GS operator of `GSsparse` and
    `GSsparse4thOrder` is a Kronecker sum ``A_R (x) I + I (x) A_Z``: each
    interior row couples a node only to nodes on the same R line or the same
    Z line, the R couplings do not depend on Z and the Z couplings do not
    depend on R (Dirichlet rows are the identity). The system is solved by
    matrix decomposition: with ``A_Z^T = W diag(lam) W^-1``, the interior
    unknowns ``X`` satisfy ``(A_R + lam_k I) (X W)[:, k] = (B W)[:, k]``,
    i.e. one banded solve in R per Z eigenmode.

    The answer agrees with `GSLUSolver` to round-off. The separability, real
    eigenvalues, the conditioning of ``W`` and a test solve are checked at
    construction; a ValueError is raised if any check fails.
    """

    def __init__(
        self,
        R: np.ndarray,
        Z: np.ndarray,
        *,
        order: int = 4,
        dtype: type | np.dtype = np.float64,
    ) -> None:
        """
        Build the operator and its separable factorisation.

        Parameters
        ----------
        R : np.ndarray
            Radial grid, shape (nx, ny), uniform.
        Z : np.ndarray
            Vertical grid, shape (nx, ny), uniform.
        order : int, optional
            Order of the finite-difference operator, 2 or 4 (default 4).
        dtype : type or np.dtype, optional
            Floating point type (only float64 is supported).
        """
        if R.shape != Z.shape:
            raise ValueError(
                f"shape mismatch: Shapes of radial grid ({R.shape}) and longitudinal grid ({Z.shape}) do not match"
            )
        if np.dtype(dtype) != np.float64:
            raise ValueError("GSSeparableSolver supports float64 only")
        Rmin, Rmax = float(R[0, 0]), float(R[-1, 0])
        Zmin, Zmax = float(Z[0, 0]), float(Z[0, -1])
        if order == 2:
            operator = GSsparse(Rmin, Rmax, Zmin, Zmax, dtype=dtype)
        elif order == 4:
            operator = GSsparse4thOrder(Rmin, Rmax, Zmin, Zmax, dtype=dtype)
        else:
            raise ValueError(
                f"Cannot create sparse GS operator of order {order}. Only 2 or 4 supported."
            )
        self.dtype = dtype
        self.order = order
        nx, ny = R.shape
        if nx < 5 or ny < 5:
            raise ValueError("GSSeparableSolver needs at least 5 points per direction")
        self.dimensions = (nx, ny)
        A = operator.discretize(nx, ny, format="csr")
        self._setup(A, nx, ny)

    def _setup(self, A: object, nx: int, ny: int) -> None:
        """
        Extract the 1D operators, check separability and factorise.

        Parameters
        ----------
        A : scipy sparse matrix
            The full GS operator (CSR), including the Dirichlet rows.
        nx, ny : int
            Grid dimensions.
        """
        indptr, indices, data = A.indptr, A.indices, A.data
        nr, nz = nx - 2, ny - 2
        i0, j0 = nx // 2, ny // 2

        # 1D operators from one interior Z line and one interior R line
        A_Z = np.zeros((nz, nz))
        A_R = np.zeros((nr, nr))
        for j in range(1, ny - 1):
            row = i0 * ny + j
            for k, v in zip(
                indices[indptr[row] : indptr[row + 1]],
                data[indptr[row] : indptr[row + 1]],
            ):
                ki, kj = divmod(int(k), ny)
                if ki == i0 and kj != j and 1 <= kj <= ny - 2:
                    A_Z[j - 1, kj - 1] = v
        for i in range(1, nx - 1):
            row = i * ny + j0
            for k, v in zip(
                indices[indptr[row] : indptr[row + 1]],
                data[indptr[row] : indptr[row + 1]],
            ):
                ki, kj = divmod(int(k), ny)
                if kj == j0 and ki != i and 1 <= ki <= nx - 2:
                    A_R[i - 1, ki - 1] = v
        diag = A.diagonal().reshape(nx, ny)[1:-1, 1:-1]
        d_R = diag[:, j0 - 1].copy()
        d_Z = diag[i0 - 1, :] - diag[i0 - 1, j0 - 1]
        A_R[np.arange(nr), np.arange(nr)] = d_R
        A_Z[np.arange(nz), np.arange(nz)] = d_Z

        # interior/boundary split; boundary couplings go to the right-hand side
        interior = np.zeros((nx, ny), dtype=bool)
        interior[1:-1, 1:-1] = True
        self._fi = np.flatnonzero(interior.reshape(-1))
        self._fb = np.flatnonzero(~interior.reshape(-1))
        A_ii = A[self._fi][:, self._fi]
        self._A_ib = A[self._fi][:, self._fb].tocsr()

        # separability check: A_ii == kron(A_R, I) + kron(I, A_Z)
        kron_sum = kron(csr_matrix(A_R), identity(nz)) + kron(
            identity(nr), csr_matrix(A_Z)
        )
        scale = abs(A_ii).max()
        if abs(A_ii - kron_sum).max() > 1e-12 * scale:
            raise ValueError("GS operator is not separable on this grid")

        # eigen-decomposition of A_Z^T
        lam, W = np.linalg.eig(A_Z.T)
        if (
            np.max(np.abs(lam.imag)) > 1e-10 * np.max(np.abs(lam))
            or np.max(np.abs(W.imag)) > 0
        ):
            raise ValueError(
                "Z operator has complex eigenvalues: separable solver not applicable"
            )
        lam, W = lam.real, W.real
        self.condition_number = float(np.linalg.cond(W))
        if self.condition_number > 1e4:
            raise ValueError(
                f"Z eigenvector matrix too ill-conditioned ({self.condition_number:.1e})"
            )
        self._W = np.ascontiguousarray(W)
        self._W_inv = np.ascontiguousarray(np.linalg.inv(W))

        # banded factorisations of A_R + lam_k I
        rows, cols = np.nonzero(A_R)
        self._kl = int(max(rows - cols)) if len(rows) else 0
        self._ku = int(max(cols - rows)) if len(rows) else 0
        band = np.zeros((nr, self._kl + self._ku + 1))
        for i, c in zip(rows, cols):
            band[i, self._kl + c - i] = A_R[i, c]
        self._lu = _band_lu_batch(band, np.ascontiguousarray(lam), self._kl, self._ku)
        self._nr, self._nz = nr, nz

        # accuracy check against the full operator
        b = np.random.default_rng(0).standard_normal(nx * ny)
        x = self.solve(None, b)
        residual = np.max(np.abs(A @ x - b)) / np.max(np.abs(b))
        if not np.isfinite(residual) or residual > 1e-9:
            raise ValueError(f"separable solver check failed (residual {residual:.1e})")
        self.check_residual = float(residual)

    def solve(self, xi: np.ndarray | None, rhs: np.ndarray) -> np.ndarray:
        """
        Solve the GS linear system for the given right-hand side.

        Parameters
        ----------
        xi : np.ndarray or None
            Ignored (kept for interface compatibility with the other solvers).
        rhs : np.ndarray
            Right-hand side on the full grid (boundary values on the boundary
            nodes, source term on the interior nodes), shape (nx, ny) or flat.

        Returns
        -------
        np.ndarray
            Solution on the full grid, flattened (C order).
        """
        x = np.array(rhs, dtype=np.float64).reshape(-1)
        b = x[self._fi] - self._A_ib @ x[self._fb]
        y = (b.reshape(self._nr, self._nz) @ self._W).T.copy()
        _band_solve_batch(self._lu, self._kl, self._ku, y)
        x[self._fi] = (y.T @ self._W_inv).reshape(-1)
        return x
