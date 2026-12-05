"""
Module for solving the static forward and inverse GS problems.

Copyright 2025 UKAEA, UKRI-STFC, and The Authors, as per the COPYRIGHT and README files.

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

import hashlib
from collections import OrderedDict
from copy import deepcopy
from warnings import warn

import numpy as np

from . import gradshafranov, multigrid
from . import nk_solver_H as nk_solver
from .gradshafranov import Greens
from .gs_solver import GSDSTSolver, GSLUSolver, GSSeparableSolver
from .inverse import Inverse_optimizer, _solve_regularized_lstsq
from .multigrid import createMultigridSolver

# ----------------------------------------------------------------------------
# Geometry cache shared by NKGSsolver instances (opt-in: reuse_geometry=True)
# ----------------------------------------------------------------------------
# Objects that depend only on the computational grid (and on the linear solver
# settings) are stored here, so that solvers built on the same grid reuse them
# instead of rebuilding them. The cache keeps the most recently used grids only
# (see set_geometry_cache_size), since the boundary Green's matrix can be large
# (about 0.2 GB at 129x257, 1.6 GB at 257x513).
_GEOMETRY_CACHE: OrderedDict = OrderedDict()
_GEOMETRY_CACHE_SIZE = 1


def _grid_key(R: np.ndarray, Z: np.ndarray) -> tuple:
    """
    Exact key of a computational grid: shapes, dtypes and a hash of the
    coordinate values.

    Parameters
    ----------
    R, Z : np.ndarray
        Grid coordinate arrays of the equilibrium.

    Returns
    -------
    tuple
        Hashable key identifying the grid exactly.
    """
    h = hashlib.sha1()
    for a in (R, Z):
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return (np.shape(R), h.hexdigest())


def _geometry_cache_entry(key: tuple) -> dict:
    """
    Return the cache entry for `key` (created empty if missing), marking it as
    most recently used and evicting the oldest entries beyond the cache size.

    Parameters
    ----------
    key : tuple
        Grid key from `_grid_key`.

    Returns
    -------
    dict
        Mutable cache entry for this grid.
    """
    entry = _GEOMETRY_CACHE.pop(key, None)
    if entry is None:
        entry = {}
    _GEOMETRY_CACHE[key] = entry
    while len(_GEOMETRY_CACHE) > max(_GEOMETRY_CACHE_SIZE, 1):
        _GEOMETRY_CACHE.popitem(last=False)
    return entry


def clear_geometry_cache() -> None:
    """
    Release all cached geometry (boundary Green's matrices and linear solvers)
    shared by solvers created with ``reuse_geometry=True``. Solvers already
    created keep their own references.
    """
    _GEOMETRY_CACHE.clear()


def set_geometry_cache_size(n_grids: int) -> None:
    """
    Set how many grids the geometry cache keeps (default 1). Older grids are
    released first.

    Parameters
    ----------
    n_grids : int
        Number of grids to keep (at least 1).
    """
    global _GEOMETRY_CACHE_SIZE
    _GEOMETRY_CACHE_SIZE = max(int(n_grids), 1)
    while len(_GEOMETRY_CACHE) > _GEOMETRY_CACHE_SIZE:
        _GEOMETRY_CACHE.popitem(last=False)


class NKGSsolver:
    """
    Newton–Krylov solver for the nonlinear static Grad–Shafranov equilibrium problem.

    This class solves the nonlinear free-boundary Grad–Shafranov equation:

        Δψ = − μ₀ R Jtor(ψ)

    written as a nonlinear root-finding problem:

        F(ψ) = 0

    where:
        ψ          : plasma poloidal flux
        Jtor(ψ)     : toroidal plasma current density profile
        μ₀ R        : geometric operator coefficients

    The solver supports:

        • Forward equilibrium solving (fixed coil currents)
        • Inverse magnetic configuration optimisation

    Solver structure:
        The nonlinear system is solved using:
            - Newton–Krylov nonlinear iteration
            - Finite difference Jacobian approximations

    Solution domain:
        The spatial grid is fixed at instantiation using the
        provided equilibrium object.

    Notes
    -----
    The solver assumes:
        • Fixed computational domain
        • Fixed grid spacing
        • Compatible equilibrium geometry
    """

    #: Maximum number of times a trial step is shrunk (by 0.75 each time) when
    #: the GS residual cannot be evaluated (typically because the O-point is
    #: lost). Bounds the step-resizing loops in `forward_solve` and
    #: `inverse_solve`; 0.75**30 ~ 2e-4, i.e. the step has effectively vanished.
    max_step_shrinks = 30

    def __init__(
        self,
        eq: object,
        l2_reg: float = 1e-6,
        collinearity_reg: float = 1e-6,
        seed: int = 42,
        gs_operator_order: int | None = None,
        cache_greens: bool = True,
        solver_type: str = "LUsparse",
        mg_kwargs: dict | None = None,
        max_batch_size: int | float = 2_000_000_000,
        reuse_geometry: bool = False,
        boundary_greens: str = "full",
        lowrank_tol: float = 1e-14,
    ) -> None:
        """
        Initialise the Grad–Shafranov nonlinear solver.

        The constructor prepares all numerical operators required for
        nonlinear GS solving, including:

            • Direct sparse linear GS solver
            • Green's function boundary response operator
            • Newton–Krylov nonlinear solver backend
            • Random generator for Krylov direction perturbations

        Parameters
        ----------
        eq : object
            Equilibrium object defining the computational domain and geometry.
            Must provide the 2D grids ``eq.R`` (radial) and ``eq.Z`` (vertical) and
            ``eq.limiter_handler``. The solver grid is fixed to this domain.
        l2_reg : float, optional
            Tikhonov regularisation coefficient applied to nonlinear
            least-squares systems.
        collinearity_reg : float, optional
            Additional regularisation penalising collinear search directions in
            Krylov space. Improves numerical stability of NK iteration.
        seed : int, optional
            Random number generator seed used for Krylov perturbation generation
            and directional exploration in the nonlinear solve.
        gs_operator_order : {2, 4, None}, optional (default=None)
            Finite-difference order of the linear Grad-Shafranov operator.
            Fourth order is more accurate; second order may reduce execution
            time. Default is the highest value supported by `solver_type`. It
            is STRONGLY recommended to leave the default value.
        cache_greens : bool, optional (default=True)
            Determines whether the Greens function should be pre-calculated and
            stored, or re-calculated every time the boundary flux is computed
            (reducing memory usage by up to an order of magnitude).
        solver_type: str, optional (default='LUsparse')
            The type of linear solver to use for the GS equation. Supported
            options are 'LUsparse', 'separable', 'DST', 'multigrid'.
            'LUsparse' supports order 2,4. 'separable' solves exactly the same
            discrete system as 'LUsparse' (orders 2,4; answers agree to
            round-off) by matrix decomposition, using the separability of the
            operator: several times faster per solve and much less memory. The
            'DST' solver is faster, but only supports order 2.
            Use of 'multigrid' is discouraged and is planned to be deprecated.
        mg_kwargs: dict|None, optional (default = None)
            dict with optional keyword arguments to pass to
            `freegsnke.multigrid.createMultigridSolver` during multigrid solver
            initialization. Ignored whenever `solver_type` != 'multigrid'.
        max_batch_size : int|float, optional (default=2_000_000_000)
            Sets a maximum size (number of entries) for the batches of the Greens function when calculating the
            boundary flux, allowing for further reduction in memory footprint. Only applicable when
            `cache_greens=False`, ignored otherwise. Float type values supported for convenience (to allow for
            use of scientific notation, e.g. `max_batch_size=2e9`).
        reuse_geometry : bool, optional (default=False)
            If True, objects that depend only on the grid are shared with other
            solvers created with ``reuse_geometry=True`` on an identical grid,
            instead of being rebuilt: the boundary Green's matrix (when
            `cache_greens=True`; stored read-only) and, for
            ``solver_type="LUsparse"`` or ``"separable"``, the factorised
            linear solver. Results
            are bit-for-bit identical to building them anew. The cache keeps
            the most recent grid only by default (see `set_geometry_cache_size`
            and `clear_geometry_cache`).
        boundary_greens : str, optional (default="full")
            How the boundary flux (the Green's-function contribution of the
            plasma current to the computational boundary) is evaluated, when
            `cache_greens=True`:

            - "full": product with the full cached Green's matrix (as before).
            - "limiter": product over the grid cells inside the limiter only.
              Exact (agrees with "full" to round-off) and about twice as fast,
              since the plasma current is zero outside the limiter.
            - "lowrank": as "limiter", through a truncated singular value
              decomposition of the limiter-region Green's matrix, keeping
              singular values above `lowrank_tol` times the largest. The rank
              hardly grows with the grid, so the product is several times
              faster than "limiter" on fine grids and uses much less memory.

            In "limiter" and "lowrank" modes, any plasma current found outside
            the limiter is added exactly, computed on the fly, and
            ``greenfunc`` is None (the full matrix is not stored).
        lowrank_tol : float, optional (default=1e-14)
            Relative truncation threshold of the singular values in
            ``boundary_greens="lowrank"`` mode.

        Raises
        ------
        ValueError
            If `gs_operator_order` is not 2 or 4.

        Attributes
        ----------
        self.R, self.Z : np.ndarray
            Computational grid coordinates.

        self.nx, self.ny : int
            Grid dimensions.

        self.dRdZ : float
            Differential area element used for integration.

        self.linear_GS_solver
            Numerical solver for linearised GS equation.

        self.greenfunc
            Boundary response Green's function matrix for source points inside
            the limiter, where the plasma current is confined.

        self.nksolver
            Newton–Krylov nonlinear solver backend.

        Notes
        -----
        The solver domain cannot be changed after construction.
        A new solver instance must be created for different grids.
        """

        # store domain grid
        self.eqR = eq.R

        R = eq.R
        Z = eq.Z

        self.R = R
        self.Z = Z

        # number of grid points
        nx, ny = np.shape(R)
        self.nx = nx
        self.ny = ny

        # grid cell area element
        # used when integrating current density and flux sources
        dR = R[1, 0] - R[0, 0]
        dZ = Z[0, 1] - Z[0, 0]
        self.dRdZ = dR * dZ

        # nonlinear solver backend
        self.nksolver = nk_solver.nksolver(
            problem_dimension=self.nx * self.ny,
            l2_reg=l2_reg,
            collinearity_reg=collinearity_reg,
        )

        # geometry shared with other solvers on the same grid (opt-in)
        geometry = _geometry_cache_entry(_grid_key(R, Z)) if reuse_geometry else None
        self.reuse_geometry = bool(reuse_geometry)

        # define the GS linear solver (del*Psi=RHS with fixed RHS)
        linear_key = ("linear", solver_type, gs_operator_order)
        if (
            geometry is not None
            and solver_type in ("LUsparse", "separable")
            and linear_key in geometry
        ):
            self.linear_GS_solver = geometry[linear_key]
            self.gs_operator_order = self.linear_GS_solver.order
        else:
            self.configureLinearSolver(solver_type, gs_operator_order, mg_kwargs)
            if geometry is not None and solver_type in ("LUsparse", "separable"):
                geometry[linear_key] = self.linear_GS_solver

        # collect boundary grid indices for Dirichlet conditions
        bndry_indices = np.concatenate(
            [
                [(x, 0) for x in range(nx)],
                [(x, ny - 1) for x in range(nx)],
                [(0, y) for y in np.arange(1, ny - 1)],
                [(nx - 1, y) for y in np.arange(1, ny - 1)],
            ]
        )
        self.bndry_indices = bndry_indices

        # Cache Greens function if necessary
        if boundary_greens not in ("full", "limiter", "lowrank"):
            raise ValueError(
                f"boundary_greens must be 'full', 'limiter' or 'lowrank', not {boundary_greens!r}"
            )
        if boundary_greens != "full" and not cache_greens:
            raise ValueError(
                f"boundary_greens={boundary_greens!r} requires cache_greens=True"
            )
        self.boundary_greens = boundary_greens
        self.boundary_greens_cached = bool(cache_greens)

        if cache_greens and boundary_greens != "full":
            self.greenfunc = None
            self._max_batch_size = None
            self._setup_reduced_boundary_greens(
                eq, boundary_greens, lowrank_tol, geometry
            )
        elif cache_greens:
            if geometry is not None and "boundary_greens" in geometry:
                self.greenfunc = geometry["boundary_greens"]
            else:
                self.greenfunc = self._build_full_boundary_greens()
                if geometry is not None:
                    # shared between solvers: protect against in-place changes
                    self.greenfunc.flags.writeable = False
                    geometry["boundary_greens"] = self.greenfunc
            self._max_batch_size = None
        else:
            self.greenfunc = None
            self._max_batch_size = int(max_batch_size)

        # Precompute geometric RHS coefficient
        # Comes from GS equation:
        # Δψ = - μ₀ R Jtor
        self.rhs_before_jtor = -gradshafranov.mu0 * eq.R

        # random generator used for NK search direction exploration
        self.rng = np.random.default_rng(seed=seed)

        # what reset() needs to return the solver to this state
        self._reset_settings = dict(
            seed=seed, l2_reg=l2_reg, collinearity_reg=collinearity_reg
        )
        self._attributes_after_init = frozenset(vars(self)) | {"_attributes_after_init"}

    def reset(self) -> None:
        """
        Return the solver to the state it had right after construction, so
        that it can be reused for another solve with results bit-for-bit
        identical to those of a newly created solver.

        Restores the random generator (from the original seed) and the
        Newton–Krylov solver (original regularisation, empty Krylov basis), and
        removes all attributes set by previous solves (results such as
        ``relative_change`` or ``jtor``, and internal state). The grid-dependent
        objects (boundary Green's matrix, linear solver) are kept, which is
        what makes reuse cheaper than building a new solver.

        Notes
        -----
        Only the solver is reset. The ``eq`` and ``profiles`` objects passed to
        a solve keep their own state (for example the core mask that
        ``profiles`` remembers between calls); use fresh ones, or copies, for
        each independent solve.
        """
        for name in list(vars(self)):
            if name not in self._attributes_after_init:
                delattr(self, name)
        settings = self._reset_settings
        self.nksolver = nk_solver.nksolver(
            problem_dimension=self.nx * self.ny,
            l2_reg=settings["l2_reg"],
            collinearity_reg=settings["collinearity_reg"],
        )
        self.rng = np.random.default_rng(seed=settings["seed"])

    def _boundary_greens_on_cells(self, cells: np.ndarray) -> np.ndarray:
        """
        Green's matrix from the given grid cells (sources) to the boundary
        nodes, i.e. the columns ``cells`` of the full boundary Green's matrix
        reshaped to (n_boundary_nodes, nx*ny), with the same values.

        Parameters
        ----------
        cells : np.ndarray
            Flat (C-order) indices of the source grid cells.

        Returns
        -------
        np.ndarray
            Array of shape (n_boundary_nodes, len(cells)), including the dRdZ
            factor; columns of boundary-node sources are zero, as in the full
            matrix.
        """
        bndry_indices = self.bndry_indices
        n_bndry_nodes = bndry_indices.shape[0]
        R_1D = self.R[:, 0]
        Z_1D = self.Z[0, :]
        Rc = self.R.reshape(-1)[cells]
        Zc = self.Z.reshape(-1)[cells]
        g = np.empty((n_bndry_nodes, len(cells)))
        num_batches = min(16, max(n_bndry_nodes, 1))
        batch_len = max(n_bndry_nodes // num_batches, 1)
        for start in range(0, n_bndry_nodes, batch_len):
            end = min(start + batch_len, n_bndry_nodes)
            Greens(
                Rc[np.newaxis, :],
                Zc[np.newaxis, :],
                R_1D[bndry_indices[start:end, 0]][:, np.newaxis],
                Z_1D[bndry_indices[start:end, 1]][:, np.newaxis],
                scale_factor=self.dRdZ,
                out=g[start:end],
            )
        # sources on boundary nodes are excluded, as in the full matrix
        bndry_flat = bndry_indices[:, 0] * self.ny + bndry_indices[:, 1]
        g[:, np.isin(cells, bndry_flat)] = 0
        return g

    def _setup_reduced_boundary_greens(
        self, eq: object, mode: str, lowrank_tol: float, geometry: dict | None
    ) -> None:
        """
        Prepare the boundary-flux data for ``boundary_greens`` modes "limiter"
        and "lowrank" (see `__init__`), reusing the geometry cache if enabled.

        Parameters
        ----------
        eq : FreeGSNKE equilibrium object
            Provides the limiter mask (``eq.limiter_handler.mask_inside_limiter``).
        mode : str
            "limiter" or "lowrank".
        lowrank_tol : float
            Relative singular value threshold ("lowrank" only).
        geometry : dict or None
            Geometry cache entry for this grid, or None.
        """
        handler = getattr(eq, "limiter_handler", None)
        if handler is None or not hasattr(handler, "mask_inside_limiter"):
            raise ValueError(
                f"boundary_greens={mode!r} needs the limiter mask "
                "(eq.limiter_handler.mask_inside_limiter)"
            )
        mask = np.asarray(handler.mask_inside_limiter, dtype=bool).reshape(-1)
        key = (
            "boundary",
            mode,
            float(lowrank_tol) if mode == "lowrank" else None,
            hashlib.sha1(np.packbits(mask).tobytes()).hexdigest(),
        )
        if geometry is not None and key in geometry:
            data = geometry[key]
        else:
            cells_in = np.flatnonzero(mask)
            g_in = self._boundary_greens_on_cells(cells_in)
            data = {"cells_in": cells_in, "cells_out": np.flatnonzero(~mask)}
            if mode == "limiter":
                data["G_in"] = g_in
            else:
                U, S, Vt = np.linalg.svd(g_in, full_matrices=False)
                rank = max(int(np.sum(S > lowrank_tol * S[0])), 1)
                data["US"] = np.ascontiguousarray(U[:, :rank] * S[np.newaxis, :rank])
                data["Vt"] = np.ascontiguousarray(Vt[:rank])
                del U, S, Vt, g_in
            for arr in data.values():
                arr.flags.writeable = False
            if geometry is not None:
                geometry[key] = data
        self._boundary_data = data
        self.boundary_greens_rank = data["Vt"].shape[0] if mode == "lowrank" else None

    def _build_full_boundary_greens(self) -> np.ndarray:
        """
        Calculates the Greens function giving the responses of boundary nodes to internal nodes:
        Jtor(R',Z') → ψ_boundary(R,Z)

        Fills the array sequentially to optimize memory usage.

        Returns
        -------
        np.ndarray
            3D array of shape (n_boundary_points, nx, ny) mapping source plasma
            current density to boundary flux.
        """

        bndry_indices = self.bndry_indices
        n_bndry_nodes = bndry_indices.shape[0]

        R_1D = self.R[:, 0]
        Z_1D = self.Z[0, :]

        # Pre-allocate full array
        greenfunc = np.empty(
            (n_bndry_nodes, self.R.shape[0], self.R.shape[1]),
        )

        # Computation is performed in batches, to limit memory consumption
        # Batches correspond to slices over ROWS of the Green's function

        num_batches = 16  # fine-tuned to balance memory vs. compute needs
        batch_len = n_bndry_nodes // num_batches  # number of rows in the batch

        for i in range(num_batches):

            start = i * batch_len
            end = start + batch_len
            end = (
                end if i != num_batches - 1 else n_bndry_nodes
            )  # last batch gets the remainder

            # Fill up slice of greenfunc in-place. Applies dRdZ factor automatically.
            Greens(
                self.R[np.newaxis, :, :],
                self.Z[np.newaxis, :, :],
                R_1D[bndry_indices[:, 0]][start:end, np.newaxis, np.newaxis],
                Z_1D[bndry_indices[:, 1]][start:end, np.newaxis, np.newaxis],
                scale_factor=self.dRdZ,
                out=greenfunc[start:end, :, :],
            )

            # filter out Greens(x,y;x,y), to prevent infinity/NaNs
            greenfunc[start:end, bndry_indices[:, 0], bndry_indices[:, 1]] = 0

        return greenfunc

    def _calculate_boundary_flux(self) -> np.ndarray:
        """
        Compute boundary flux via Green's function convolution: psi_bnd = ∫ G(R,Z; R',Z') Jtor(R',Z') dR'dZ'

        Implemented using tensor contraction.

        If Green's function was precomputed, uses the cached version. Otherwise, computes it on the fly.

        Returns
        -------
        np.ndarray
            Flux at the boundary grid points (ordered as `bndry_indices`)
        """

        # Implemented using tensor contraction:
        # Contract:
        #  greenfunc axis (1,2) with jtor axis (0,1)

        if getattr(self, "boundary_greens", "full") != "full":
            data = self._boundary_data
            jtor = self.jtor.reshape(-1)
            j_in = jtor[data["cells_in"]]
            if self.boundary_greens == "limiter":
                psi_bnd = data["G_in"] @ j_in
            else:
                psi_bnd = data["US"] @ (data["Vt"] @ j_in)
            # plasma current outside the limiter (normally none): add it exactly
            j_out = jtor[data["cells_out"]]
            if np.any(j_out):
                nz = np.flatnonzero(j_out)
                cells = data["cells_out"][nz]
                psi_bnd = psi_bnd + self._boundary_greens_on_cells(cells) @ j_out[nz]

        elif self.greenfunc is not None:
            psi_bnd = np.tensordot(self.greenfunc, self.jtor, axes=([1, 2], [0, 1]))

        else:

            # Computation is performed in batches, to limit memory consumption
            # Batches correspond to contiguous groups of FULL ROWS of the Green's function
            # (only last dimension is sliced)

            bndry_indices = self.bndry_indices
            n_bndry_nodes = bndry_indices.shape[0]

            R_1D = self.R[:, 0]
            Z_1D = self.Z[0, :]

            psi_bnd = np.empty(n_bndry_nodes)

            # calculating psi_bnd in 16 batches reduces total RSS contribution to 0.25*greenfunc.nbytes
            default_num_batches = 16

            # determine maximum number of rows allowed for a batch
            max_batch_len = self._max_batch_size // (self.nx * self.ny)

            # determine number of rows in a batch
            batch_len = n_bndry_nodes // default_num_batches
            batch_len = min(batch_len, max_batch_len)
            batch_len = max(batch_len, 2)  # ensure at least two rows are in a batch

            # warn when user-provided is not applied
            if max_batch_len < 2:
                warn(
                    f"Provided max_batch_size {self._max_batch_size} not honored "
                    "as it violates the minimum allowed number of batch rows."
                    f"(total rows: {self.bndry_indices.shape[0]}; row size: {self.nx*self.ny}, max rows req: {max_batch_len})"
                )

            # calculate number of batches (adds one more if there is a remainder)
            num_batches = (n_bndry_nodes - 1) // batch_len + 1

            # pre-allocate re-usable buffer
            greenfunc_buff = np.empty((batch_len, self.nx, self.ny))

            for i in range(num_batches):

                start = i * batch_len
                end = start + batch_len
                end = min(end, n_bndry_nodes)  # last batch can be smaller

                greenfunc = greenfunc_buff[: end - start]

                # Calculate greenfunc for these boundary nodes. Applies dRdZ factor automatically.
                Greens(
                    self.R[np.newaxis, :, :],
                    self.Z[np.newaxis, :, :],
                    R_1D[bndry_indices[:, 0]][start:end, np.newaxis, np.newaxis],
                    Z_1D[bndry_indices[:, 1]][start:end, np.newaxis, np.newaxis],
                    scale_factor=self.dRdZ,
                    out=greenfunc,
                )

                # filter out values at boundary Greens(x,y;x,y), to prevent infinity/NaNs
                greenfunc[:, bndry_indices[:, 0], bndry_indices[:, 1]] = 0

                # weighted sum over the last two axes
                psi_bnd[start:end] = np.tensordot(
                    greenfunc, self.jtor, axes=([1, 2], [0, 1])
                )

        return psi_bnd

    def __build_masked_boundary_greens(self, source_mask: np.ndarray) -> np.ndarray:
        """

        NOT SUPPORTED currently. Kept for future development.

        Build the boundary Green matrix for a selected set of source points.

        Singular self-interactions are removed when the selected sources include
        points on the computational boundary, and the matrix includes the cell
        area element.

        Parameters
        ----------
        source_mask : np.ndarray
            Boolean mask of shape (nx, ny) selecting the source grid points.

        Returns
        -------
        np.ndarray
            Matrix of shape (n_boundary_points, n_sources) mapping source plasma
            current density to boundary flux.
        """

        raise NotImplementedError(
            "Masked boundary Green's functionalities not currently supported in GSstaticsolver"
        )

    def __calculate_masked_boundary_flux_from_jtor(
        self, jtor: np.ndarray
    ) -> np.ndarray:
        """

        NOT SUPPORTED currently. Kept for future development.

        Return boundary flux from plasma current inside the limiter.

        Parameters
        ----------
        jtor : np.ndarray
            Toroidal current density on the grid, shape (nx, ny).

        Returns
        -------
        np.ndarray
            Flux at the boundary grid points (ordered as `bndry_indices`).
        """

        raise NotImplementedError(
            "Masked boundary Green's functionalities not currently supported in GSstaticsolver"
        )

    def configureLinearSolver(
        self, solver_type: str, order: int | None, mg_kwargs: dict | None
    ) -> (
        GSLUSolver
        | GSSeparableSolver
        | GSDSTSolver
        | multigrid.MGJacobi
        | multigrid.MGDirect
    ):
        """
        Creates and assigns the linear solver `self.linear_GS_solver` using the arguments provided.

        Also sets the attribute `self.gs_operator_order`.

        Parameters
        ----------
        solver_type: str
            The type of linear solver to use for the GS equation. Supported options are 'LUsparse',
            'DST', 'multigrid'.
        order : int|None
            Order of differential operators used in calculations.
            Must be either 2 or 4, or None to use the selected solver's default.
        mg_kwargs: dict|None
            dict with kwargs to pass to `freegsnke.multigrid.createMultigridSolver` during multigrid solver
            initialization. Ignored whenever `solver_type` != 'multigrid'.
        """

        if solver_type == "LUsparse":
            if order is None:
                order = 4
            self.linear_GS_solver = GSLUSolver(self.R, self.Z, order=order)
        elif solver_type == "separable":
            if order is None:
                order = 4
            self.linear_GS_solver = GSSeparableSolver(self.R, self.Z, order=order)

        elif solver_type == "DST":
            if order is None:
                order = 2
            self.linear_GS_solver = GSDSTSolver(self.R, self.Z, order=order)

        elif solver_type == "multigrid":

            if order is None:
                order = 4
            if mg_kwargs is None:
                mg_kwargs = {}
            elif not isinstance(mg_kwargs, dict):
                raise TypeError("mg_kwargs needs to be of type dict")

            self.linear_GS_solver = createMultigridSolver(
                self.R,
                self.Z,
                order,
                **mg_kwargs,
            )

        else:
            raise ValueError(f"Solver type {solver_type} not recognized")

        self.gs_operator_order = self.linear_GS_solver.order

        return self.linear_GS_solver

    def freeboundary(
        self, plasma_psi: np.ndarray, tokamak_psi: np.ndarray, profiles: object
    ) -> None:
        """
        Apply free-boundary Grad–Shafranov boundary conditions and compute
        plasma current source terms.

        This routine constructs the nonlinear source term and boundary
        flux conditions required to solve the Grad–Shafranov equation:

            Δψ = − μ₀ R Jtor(ψ)

        in free-boundary form.

        The algorithm performs three main tasks:

            (1) Compute toroidal current density:
                    Jtor(ψ_total)

            (2) Compute RHS source term for linear GS solve

            (3) Compute boundary flux contributions using Green's functions

        The total flux used is:

            ψ_total = ψ_tokamak + ψ_plasma

        Parameters
        ----------
        plasma_psi : np.ndarray
            Flattened plasma poloidal flux vector, shape (nx * ny,).
        tokamak_psi : np.ndarray
            Flattened vacuum flux contribution generated by the active coils and
            passive structures, shape (nx * ny,).
        profiles : object
            Profiles object providing the plasma current model Jtor(ψ).

        Notes
        -----
        • Updates the internal solver state `jtor`, `rhs` and `psi_boundary`.
        • This method is called before solving the linearised GS equation.
        • Boundary flux is computed using Green's function convolution.
        """

        # ------------------------------------------------------------
        # Compute toroidal current density profile
        #
        # Jtor = Jtor(ψ_total)
        #
        # This provides the nonlinear source term for GS equation:
        #
        #     Δψ = - μ₀ R Jtor
        # ------------------------------------------------------------
        self.jtor = profiles.Jtor(
            self.R,
            self.Z,
            (tokamak_psi + plasma_psi).reshape(self.nx, self.ny),
        )

        # RHS source term for linear GS solve
        # rhs_before_jtor already contains geometric operators
        self.rhs = self.rhs_before_jtor * self.jtor

        # ------------------------------------------------------------
        # Calculate boundary flux (flat array)
        # ------------------------------------------------------------
        psi_bnd = self._calculate_boundary_flux()

        # ------------------------------------------------------------
        # Map flattened Green's solution back to boundary grid
        # ------------------------------------------------------------
        self.psi_boundary = np.zeros_like(self.R)

        # Vertical boundaries
        self.psi_boundary[:, 0] = psi_bnd[: self.nx]
        self.psi_boundary[:, -1] = psi_bnd[self.nx : 2 * self.nx]

        # Horizontal boundaries
        self.psi_boundary[0, 1 : self.ny - 1] = psi_bnd[
            2 * self.nx : 2 * self.nx + self.ny - 2
        ]
        self.psi_boundary[-1, 1 : self.ny - 1] = psi_bnd[2 * self.nx + self.ny - 2 :]

        # ------------------------------------------------------------
        # Impose Dirichlet boundary conditions on RHS
        # Ensures linear solver respects boundary flux constraints
        # ------------------------------------------------------------
        self.rhs[0, :] = self.psi_boundary[0, :]
        self.rhs[:, 0] = self.psi_boundary[:, 0]
        self.rhs[-1, :] = self.psi_boundary[-1, :]
        self.rhs[:, -1] = self.psi_boundary[:, -1]

    def F_function(
        self, plasma_psi: np.ndarray, tokamak_psi: np.ndarray, profiles: object
    ) -> np.ndarray:
        """
        Compute the nonlinear Grad–Shafranov residual written as a root-finding problem.

        The Grad–Shafranov equation is solved in residual form:

            F(ψ_plasma) = ψ_plasma − G(ψ_boundary, Jtor(ψ_plasma))

        where:
            G(...) represents the solution of the linearised GS operator
            with given boundary conditions and toroidal current source.

        The equilibrium solution satisfies:

            F(ψ_plasma) = 0

        Physically, this measures the mismatch between:
            • The current plasma flux field
            • The flux predicted by solving the linear GS equation
              with the computed toroidal current density.

        Parameters
        ----------
        plasma_psi : np.ndarray
            Flattened plasma poloidal flux vector, shape (nx * ny,).
        tokamak_psi : np.ndarray
            Flattened vacuum flux contribution from the active coils and passive
            conducting structures, same shape as `plasma_psi`.
        profiles : object
            Plasma profile model used to compute the toroidal current density
            Jtor(ψ).

        Returns
        -------
        np.ndarray
            Nonlinear GS residual vector (flattened).
            Root of this function corresponds to GS equilibrium.

        Notes
        -----
        This formulation is used for:
            • Newton–Krylov nonlinear solves
            • Picard fixed-point iterations
            • Residual diagnostics during equilibrium solving
        """

        # ------------------------------------------------------------
        # Solve free-boundary GS problem components:
        #
        # This step computes:
        #   - Updated boundary flux
        #   - Toroidal current density source term
        #
        # Results are stored internally in:
        #   self.psi_boundary
        #   self.rhs
        # ------------------------------------------------------------
        self.freeboundary(plasma_psi, tokamak_psi, profiles)

        # ------------------------------------------------------------
        # Solve linearised GS equation:
        #
        # linear_GS_solver solves:
        #
        #     Δψ = RHS(Jtor(ψ), boundary conditions)
        #
        # and returns predicted plasma flux field.
        #
        # The residual measures the difference between:
        #     Actual ψ_plasma
        #     Predicted GS solution
        # ------------------------------------------------------------
        residual = plasma_psi - (
            self.linear_GS_solver(self.psi_boundary, self.rhs)
        ).reshape(-1)

        return residual

    def port_critical(self, eq: object, profiles: object) -> None:
        """
        Transfer critical equilibrium and topology information from the
        plasma profile solver to the equilibrium object after solving
        the Grad–Shafranov equation.

        This function synchronises diagnostic and structural information
        between the profile model and equilibrium container. It is typically
        called after a successful GS solve.

        The following information is transferred:

            • Magnetic axis (O-point)
            • X-point locations (if present)
            • Plasma boundary and limiter flags
            • Total plasma current estimate
            • Plasma profile state snapshot
            • Tokamak vacuum flux (if available)

        Parameters
        ----------
        eq : object
            Equilibrium object that will be updated in-place.
        profiles : object
            Profile object used during GS solution. Must provide ``xpt`` (X-point
            locations), ``opt`` (O-point / magnetic axis data), ``psi_bndry``
            (boundary flux value), ``flag_limiter`` (limiter configuration flag),
            ``jtor`` (toroidal current density profile), ``copy`` and, optionally,
            ``has_relevant_xpoint`` (whether an X-point defines a relevant
            separatrix in the solution domain).

        Notes
        -----
        Updates are performed in-place on the equilibrium object.

        This routine ensures consistency between:
            - Plasma topology diagnostics
            - Flux solution storage
            - Current profile bookkeeping

        It is primarily used internally by forward and inverse solvers.
        """

        eq.solved = True

        eq.xpt = np.copy(profiles.xpt)
        eq.opt = np.copy(profiles.opt)
        eq.psi_axis = eq.opt[0, 2]

        eq.psi_bndry = profiles.psi_bndry
        eq.flag_limiter = profiles.flag_limiter
        eq.has_relevant_xpoint = getattr(
            profiles, "has_relevant_xpoint", len(profiles.xpt) > 0
        )

        eq._current = np.sum(profiles.jtor) * self.dRdZ
        eq._profiles = profiles.copy()

        try:
            eq.tokamak_psi = self.tokamak_psi.reshape(self.nx, self.ny)
        except Exception:
            pass

    def _newton_polish(
        self,
        psi_start: np.ndarray,
        profiles: object,
        target_relative_tolerance: float,
        maxiter: int,
    ):
        """
        Standard matrix-free Newton–Krylov solve of F(ψ) = 0 from ``psi_start``.

        Uses ``scipy.optimize.newton_krylov`` (LGMRES inner solver, Armijo line
        search) on the residual scaled by the dynamic range of ``psi_start``, so
        that its max-norm tolerance matches ``relative_del_residual``.

        Returns
        -------
        (psi, rel_change) or None
            The final flattened plasma flux and its relative residual, with the
            profiles synchronised to it; None if the solve could not produce an
            evaluable finite state.
        """
        from scipy.optimize import NoConvergence, newton_krylov

        del_psi = np.amax(psi_start) - np.amin(psi_start)
        tokamak_psi = self.tokamak_psi

        def scaled_residual(x):
            return self.F_function(x, tokamak_psi, profiles) / del_psi

        try:
            x = newton_krylov(
                scaled_residual,
                np.copy(psi_start),
                f_tol=0.5 * target_relative_tolerance,
                maxiter=maxiter,
                method="lgmres",
                inner_maxiter=60,
            )
        except NoConvergence as e:
            x = np.asarray(e.args[0]) if e.args else None
        except Exception:
            # e.g. a trial state without O-/X-points
            return None
        if (x is None) or (not np.all(np.isfinite(x))):
            return None
        try:
            res = self.F_function(x, tokamak_psi, profiles)
        except Exception:
            return None
        rel_change, _ = self.relative_del_residual(res, x)
        return np.asarray(x).reshape(-1), float(rel_change)

    def relative_norm_residual(self, res: np.ndarray, psi: np.ndarray) -> float:
        """
        Compute a relative residual using Euclidean (L2) norm normalisation.

        This function measures the magnitude of the nonlinear GS residual
        relative to the magnitude of the plasma flux field using:

            relative_residual =
                ||res||₂
                ---------
                ||ψ||₂

        where:
            res = nonlinear Grad–Shafranov residual vector
            ψ   = plasma poloidal flux field

        This provides a scale-invariant convergence metric for nonlinear
        equilibrium solves.

        Parameters
        ----------
        res : np.ndarray
            Flattened nonlinear Grad–Shafranov residual vector.
        psi : np.ndarray
            Flattened plasma poloidal flux field.

        Returns
        -------
        float
            Dimensionless relative L2 residual.

        Notes
        -----
        • This metric is sensitive to small ||ψ|| values.
        • Used as a primary convergence indicator during nonlinear solves.
        """
        return np.linalg.norm(res) / np.linalg.norm(psi)

    def relative_del_residual(
        self, res: np.ndarray, psi: np.ndarray
    ) -> tuple[float, float]:
        """
        Compute a relative residual measure based on the range (max − min)
        of the residual and flux field.

        This metric measures relative variation using amplitude range
        rather than L2 norms, and is useful for detecting large-scale
        flux structure errors.

        The relative residual is defined as:

            relative_residual =
                ( max(res) − min(res) )
                ------------------------
                ( max(ψ) − min(ψ) )

        where:
            ψ = plasma poloidal flux field
            res = nonlinear GS residual vector

        This quantity is dimensionless and provides a scale-invariant
        measure of solution error magnitude.

        Parameters
        ----------
        res : np.ndarray
            Flattened nonlinear Grad–Shafranov residual vector.
        psi : np.ndarray
            Flattened plasma poloidal flux field.

        Returns
        -------
        rel_residual : float
            Relative residual defined using amplitude range normalisation.
        del_psi : float
            Flux amplitude range, max(ψ) − min(ψ).

        Notes
        -----
        • Range-based metrics are less sensitive to localised spikes
          than pointwise residuals.

        • If ψ has very small dynamic range, this metric may become
          ill-conditioned.

        • Used internally as a convergence and stability diagnostic.
        """

        del_psi = np.amax(psi) - np.amin(psi)
        del_res = np.amax(res) - np.amin(res)
        return del_res / del_psi, del_psi

    def forward_solve(
        self,
        eq: object,
        profiles: object,
        target_relative_tolerance: float,
        max_solving_iterations: int = 100,
        Picard_handover: float = 0.11,
        step_size: float = 2.5,
        scaling_with_n: float = -1.0,
        target_relative_unexplained_residual: float = 0.2,
        max_n_directions: int = 16,
        max_rel_update_size: float = 0.2,
        clip: float = 10,
        force_up_down_symmetric: bool = False,
        verbose: bool = False,
        suppress: bool = False,
        newton_polish: bool | None = None,
        newton_polish_threshold: float = 3e-3,
        newton_polish_maxiter: int = 40,
    ) -> None:
        """
        Solve the forward static Grad–Shafranov (GS) equilibrium problem.

        This method computes the plasma poloidal flux ψ_plasma that satisfies
        the nonlinear static Grad–Shafranov equation:

            F(ψ_plasma; ψ_tokamak, profiles) = 0

        where:
            ψ_tokamak  : vacuum flux generated by metal currents
            profiles   : plasma current profile specification (Jtor(ψ))

        The total flux is:

            ψ_total = ψ_tokamak + ψ_plasma

        The nonlinear system is solved using a hybrid scheme:
            • Picard iterations when far from convergence
            • Newton–Krylov (NK) iterations when close to solution

        The final solution is written to:

            eq.plasma_psi

        Parameters
        ----------
        eq : object
            Equilibrium object providing the metal currents (via ``eq.tokamak``),
            the initial guess ``eq.plasma_psi`` and the Green's functions
            ``eq._vgreen``. Updated in-place.
        profiles : object
            Profiles object defining the plasma current model Jtor(ψ).

        target_relative_tolerance : float
            Iterations stop when the relative nonlinear residual
            falls below this value.

        max_solving_iterations : int, optional
            Maximum allowed nonlinear iterations.

        Picard_handover : float
            Relative residual threshold above which Picard
            iteration is used instead of Newton–Krylov.

        step_size : float
            Proposed NK step magnitude scaling factor.

        scaling_with_n : float
            Additional scaling applied to NK step depending
            on iteration count: (1 + n_it)**scaling_with_n.

        target_relative_unexplained_residual : float in (0,1)
            NK internal Arnoldi iteration stops once this
            fraction of the initial residual is explained.

        max_n_directions : int
            Maximum number of Krylov directions explored.

        max_rel_update_size : float
            Maximum allowed relative update to ψ_plasma.
            Larger updates are rescaled.

        clip : float
            Maximum magnitude of update contribution from
            each explored Krylov direction.

        force_up_down_symmetric : bool
            If True, enforces up-down symmetry at each step.

        verbose : bool
            Enables detailed iteration logging.

        suppress : bool
            Suppresses all print output.

        newton_polish : bool or None
            Once the relative residual is at or below ``newton_polish_threshold``,
            finish the solve with a standard matrix-free Newton–Krylov method
            (``scipy.optimize.newton_krylov``, LGMRES inner solver) instead of the
            built-in iterations. This needs a residual that is smooth in ψ, so it
            is meant for profiles with ``edge_smoothing=True``; with a binary
            plasma mask the residual is piecewise constant near the solution and
            the finish stage cannot converge. None (default) turns it on exactly
            when ``profiles.edge_smoothing`` is True. If the finish stage fails,
            the best state found so far is kept.

        newton_polish_threshold : float
            Relative residual at which the finish stage takes over.

        newton_polish_maxiter : int
            Maximum number of outer Newton iterations of the finish stage.

        Notes
        -----
        Updates ``eq.plasma_psi``, the profiles (via ``Jtor``) and the internal
        convergence diagnostics.

        This solver includes:
            • Adaptive initialisation
            • Residual-based step control
            • Trust-region-style update limiting
            • Automatic fallback between Picard and NK
            • Residual collinearity detection
            • Symmetry enforcement (optional)

        The algorithm is designed for robustness in highly
        nonlinear free-boundary equilibrium problems.

        If no step size along the proposed update yields an evaluable residual
        (e.g. every step loses the O-point) within ``self.max_step_shrinks``
        reductions, the solve stops early instead of retrying indefinitely:
        ``self.step_exhausted`` is set to True, a RuntimeWarning is issued, and
        ``eq`` is updated with the best state found (not converged; check
        ``self.relative_change``). A non-finite Newton–Krylov update is replaced
        by a Picard update before any resizing.
        """

        # suppress overrides verbose
        if suppress:
            verbose = False

        picard_flag = 0
        step_exhausted = False
        self.step_exhausted = False
        if newton_polish is None:
            newton_polish = bool(getattr(profiles, "edge_smoothing", False))
        self.newton_polish_used = False

        # ------------------------------------------------------------
        # Initial trial plasma flux
        # Optionally enforce up-down symmetry
        # ------------------------------------------------------------
        if force_up_down_symmetric:
            trial_plasma_psi = 0.5 * (eq.plasma_psi + eq.plasma_psi[:, ::-1]).reshape(
                -1
            )
            self.shape = np.shape(eq.plasma_psi)
        else:
            trial_plasma_psi = np.copy(eq.plasma_psi).reshape(-1)

        # compute vacuum (metal) flux ψ_tokamak
        self.tokamak_psi = eq.tokamak.getPsitokamak(vgreen=eq._vgreen).reshape(-1)

        # Logging setup
        log = ["-----", "Forward static solve starting..."]

        # ------------------------------------------------------------
        # Validate initial guess
        # Attempt to compute residual F(ψ)
        # If failure (e.g. no O-point/core mask), scale ψ and retry
        # ------------------------------------------------------------
        control_trial_psi = False
        n_up = 0.0 + 4 * eq.solved

        while (control_trial_psi is False) and (n_up < 10):
            try:
                res0 = self.F_function(trial_plasma_psi, self.tokamak_psi, profiles)
                control_trial_psi = True
                log.append("Initial guess for plasma_psi successful, residual found.")

            except Exception:
                trial_plasma_psi /= 0.8
                n_up += 1
                log.append("Initial guess for plasma_psi failed, trying to scale...")

        # fallback default initialization if scaling fails
        if control_trial_psi is False:
            log.append("Default plasma_psi initialisation and adjustment invoked.")
            eq.plasma_psi = trial_plasma_psi = eq.create_psi_plasma_default(
                adaptive_centre=True
            )
            eq.adjust_psi_plasma()
            trial_plasma_psi = np.copy(eq.plasma_psi).reshape(-1)
            res0 = self.F_function(trial_plasma_psi, self.tokamak_psi, profiles)
            control_trial_psi = True

        # store initial toroidal current profile
        jtor = getattr(profiles, "jtor", None)
        self.jtor_at_start = None if jtor is None else np.copy(jtor)

        # ------------------------------------------------------------
        # Initial convergence diagnostics
        # ------------------------------------------------------------
        norm_rel_change = self.relative_norm_residual(res0, trial_plasma_psi)
        rel_change, del_psi = self.relative_del_residual(res0, trial_plasma_psi)
        self.relative_change = 1.0 * rel_change
        self.norm_rel_change = [norm_rel_change]

        self.best_relative_change = 1.0 * rel_change
        self.best_psi = trial_plasma_psi

        args = [self.tokamak_psi, profiles]

        # initial Krylov search direction = residual
        starting_direction = np.copy(res0)

        log.append(f"Initial relative error = {rel_change:.2e}")
        if verbose:
            for x in log:
                print(x)

        self.initial_rel_residual = 1.0 * rel_change

        log.append("-----")

        # ------------------------------------------------------------
        # Main nonlinear solve loop
        # Hybrid Picard / Newton–Krylov
        # ------------------------------------------------------------
        iterations = 0
        while (rel_change > target_relative_tolerance) * (
            iterations < max_solving_iterations
        ):

            # hand over to the Newton–Krylov finish stage (see below)
            if newton_polish and rel_change <= newton_polish_threshold:
                break

            # --------------------------------------------------------
            # Choose solver type
            # --------------------------------------------------------
            # -------- Picard iteration --------
            if rel_change > Picard_handover:
                log.append("Picard iteration: " + str(iterations))
                # using Picard instead of NK

                if picard_flag < min(max_solving_iterations - 1, 3):
                    # make picard update to the flux up-down symmetric
                    # this combats the instability of picard iterations
                    res0_2d = res0.reshape(self.nx, self.ny)
                    res0 = 0.5 * (res0_2d + res0_2d[:, ::-1]).reshape(-1)
                    picard_flag += 1
                else:
                    # update = -1.0 * res0
                    picard_flag = 1

                # standard Picard update
                update = -1.0 * res0

            # -------- Newton–Krylov iteration --------
            else:
                log.append("-----")
                log.append("Newton-Krylov iteration: " + str(iterations))
                picard_flag = False
                self.nksolver.Arnoldi_iteration(
                    x0=trial_plasma_psi.copy(),
                    dx=starting_direction.copy(),
                    R0=res0.copy(),
                    F_function=self.F_function,
                    args=args,
                    step_size=step_size,
                    scaling_with_n=scaling_with_n,
                    target_relative_unexplained_residual=target_relative_unexplained_residual,
                    max_n_directions=max_n_directions,
                    clip=clip,
                )
                update = 1.0 * self.nksolver.dx
                log.append(
                    f"...number of Krylov vectors used =  {len(self.nksolver.coeffs)}"
                )

            # --------------------------------------------------------
            # Guard against non-finite updates
            # (shrinking a NaN/inf step can never make it valid)
            # --------------------------------------------------------
            if not np.all(np.isfinite(update)):
                log.append("Non-finite update found, replaced with a Picard update.")
                update = -1.0 * res0

            # --------------------------------------------------------
            # Optional symmetry enforcement
            # --------------------------------------------------------
            if force_up_down_symmetric:
                log.append("Forcing up-dpwn symmetry of the plasma.")
                update = update.reshape(self.shape)
                update = 0.5 * (update + update[:, ::-1]).reshape(-1)

            # --------------------------------------------------------
            # Trust-region style update limiting
            # --------------------------------------------------------
            del_update = np.amax(update) - np.amin(update)
            if del_update / del_psi > max_rel_update_size:
                # Reduce the size of the update as found too large
                update *= np.abs(max_rel_update_size * del_psi / del_update)
                log.append("Update too large, resized.")

            # --------------------------------------------------------
            # Attempt update
            # If critical points disappear, shrink step
            # --------------------------------------------------------
            new_residual_flag = True
            n_shrinks = 0
            while new_residual_flag and (n_shrinks <= self.max_step_shrinks):
                try:
                    # check update does not cause the disappearance of the Opoint
                    n_trial_plasma_psi = trial_plasma_psi + update
                    new_res0 = self.F_function(
                        n_trial_plasma_psi, self.tokamak_psi, profiles
                    )
                    new_norm_rel_change = self.relative_norm_residual(
                        new_res0, n_trial_plasma_psi
                    )
                    new_rel_change, new_del_psi = self.relative_del_residual(
                        new_res0, n_trial_plasma_psi
                    )

                    new_residual_flag = False

                except Exception:
                    log.append(
                        "Update resizing triggered due to failure to find a critical points."
                    )
                    update *= 0.75
                    n_shrinks += 1

            if new_residual_flag:
                # no step size along this update keeps the residual evaluable:
                # stop rather than retry indefinitely
                log.append(
                    f"Step size exhausted after {n_shrinks} reductions (no valid critical points for any step). Stopping."
                )
                step_exhausted = True
                if verbose:
                    for x in log:
                        print(x)
                break

            # --------------------------------------------------------
            # Accept or reject update
            # --------------------------------------------------------
            if new_norm_rel_change < 1.2 * self.norm_rel_change[-1]:
                # accept update
                trial_plasma_psi = n_trial_plasma_psi.copy()

                # Detect residual collinearity
                # If residuals are nearly parallel,
                # generate random direction to escape stagnation
                try:
                    residual_collinearity = np.sum(res0 * new_res0) / (
                        np.linalg.norm(res0) * np.linalg.norm(new_res0)
                    )
                    res0 = 1.0 * new_res0
                    if (residual_collinearity > 0.9) and (picard_flag is False):
                        log.append(
                            "New starting_direction used due to collinear residuals."
                        )
                        # Generate a random Krylov vector to continue the exploration
                        # This is arbitrary and can be improved
                        starting_direction = np.sin(
                            np.linspace(0, 2 * np.pi, self.nx) * 1.5 * self.rng.random()
                        )[:, np.newaxis]
                        starting_direction = (
                            starting_direction
                            * np.sin(
                                np.linspace(0, 2 * np.pi, self.ny)
                                * 1.5
                                * self.rng.random()
                            )[np.newaxis, :]
                        )
                        starting_direction = starting_direction.reshape(-1)
                        starting_direction *= trial_plasma_psi

                    else:
                        starting_direction = np.copy(res0)
                except Exception:
                    starting_direction = np.copy(res0)
                rel_change = 1.0 * new_rel_change
                norm_rel_change = 1.0 * new_norm_rel_change
                del_psi = 1.0 * new_del_psi

            # Reject → reduce step
            else:
                reduce_by = self.relative_change / new_rel_change
                log.append("Increase in residual, update reduction triggered.")
                # log.append(reduce_by)
                new_residual_flag = True
                n_shrinks = 0
                while new_residual_flag and (n_shrinks <= self.max_step_shrinks):
                    try:
                        n_trial_plasma_psi = trial_plasma_psi + update * reduce_by
                        res0 = self.F_function(
                            n_trial_plasma_psi, self.tokamak_psi, profiles
                        )
                        new_residual_flag = False
                    except Exception:
                        log.append("reduction!")
                        reduce_by *= 0.75
                        n_shrinks += 1

                if new_residual_flag:
                    log.append(
                        f"Step size exhausted after {n_shrinks} reductions (no valid critical points for any step). Stopping."
                    )
                    step_exhausted = True
                    if verbose:
                        for x in log:
                            print(x)
                    break

                starting_direction = np.copy(res0)
                trial_plasma_psi = n_trial_plasma_psi.copy()
                norm_rel_change = self.relative_norm_residual(res0, trial_plasma_psi)
                rel_change, del_psi = self.relative_del_residual(res0, trial_plasma_psi)

                # track best solution encountered
                if rel_change < self.best_relative_change:
                    self.best_relative_change = 1.0 * rel_change
                    self.best_psi = np.copy(trial_plasma_psi)

            self.relative_change = 1.0 * rel_change
            self.norm_rel_change.append(norm_rel_change)
            log.append(f"...relative error =  {rel_change:.2e}")
            log.append("-----")

            if verbose:
                for x in log:
                    print(x)

            log = []

            iterations += 1

        # ------------------------------------------------------------
        # Newton–Krylov finish stage (smooth residuals, e.g. edge smoothing)
        # ------------------------------------------------------------
        if (
            newton_polish
            and (not step_exhausted)
            and (rel_change > target_relative_tolerance)
        ):
            if self.best_relative_change < rel_change:
                start_psi, start_rel = np.copy(self.best_psi), self.best_relative_change
            else:
                start_psi, start_rel = np.copy(trial_plasma_psi), rel_change
            if start_rel <= newton_polish_threshold:
                polished = self._newton_polish(
                    start_psi,
                    profiles,
                    target_relative_tolerance,
                    newton_polish_maxiter,
                )
                if (polished is not None) and (polished[1] < start_rel):
                    trial_plasma_psi, rel_change = polished
                    self.best_psi = np.copy(trial_plasma_psi)
                    self.best_relative_change = 1.0 * rel_change
                    self.relative_change = 1.0 * rel_change
                    self.newton_polish_used = True
                    log.append(
                        f"Newton-Krylov finish stage: relative error = {rel_change:.2e}"
                    )
                else:
                    log.append(
                        "Newton-Krylov finish stage did not improve the solution."
                    )
                    # the finish stage may have left the profiles at an
                    # exploratory state: resynchronise with the state kept
                    self.F_function(
                        (
                            self.best_psi
                            if self.best_relative_change < rel_change
                            else trial_plasma_psi
                        ),
                        self.tokamak_psi,
                        profiles,
                    )
            if verbose:
                for x in log:
                    print(x)
            log = []

        # ------------------------------------------------------------
        # Finalise solution : update eq with new solution (compare to best on record)
        # ------------------------------------------------------------
        if self.best_relative_change < rel_change:
            self.relative_change = 1.0 * self.best_relative_change
            trial_plasma_psi = np.copy(self.best_psi)
            profiles.Jtor(
                self.R,
                self.Z,
                (self.tokamak_psi + trial_plasma_psi).reshape(self.nx, self.ny),
            )
        elif step_exhausted:
            # the last successful evaluation may have been an exploratory one:
            # resynchronise the profiles with the solution being returned
            try:
                profiles.Jtor(
                    self.R,
                    self.Z,
                    (self.tokamak_psi + trial_plasma_psi).reshape(self.nx, self.ny),
                )
            except Exception as e:
                raise RuntimeError(
                    "Forward static solve stopped (step size exhausted) and the last "
                    "accepted plasma_psi can no longer be evaluated."
                ) from e
        eq.set_plasma_psi(trial_plasma_psi.reshape(self.nx, self.ny))
        self.port_critical(eq=eq, profiles=profiles)

        self.step_exhausted = step_exhausted
        if step_exhausted:
            warn(
                "Forward static solve stopped early: no step size along the update "
                "keeps valid critical points (e.g. the O-point is lost). "
                f"Returning the best state found (relative change {self.relative_change:.2e}); "
                "the solve has NOT converged.",
                RuntimeWarning,
                stacklevel=2,
            )

        # ------------------------------------------------------------
        # Print output to user
        # ------------------------------------------------------------
        if not suppress:
            if step_exhausted:
                print(
                    f"Forward static solve STOPPED (step size exhausted, no valid critical points for any step). Tolerance {self.relative_change:.2e} (vs. requested {target_relative_tolerance:.2e}) after {int(iterations)}/{int(max_solving_iterations)} iterations."
                )
            elif rel_change > target_relative_tolerance:
                print(
                    f"Forward static solve DID NOT CONVERGE. Tolerance {rel_change:.2e} (vs. requested {target_relative_tolerance:.2e}) reached in {int(iterations)}/{int(max_solving_iterations)} iterations."
                )
            else:
                print(
                    f"Forward static solve SUCCESS. Tolerance {rel_change:.2e} (vs. requested {target_relative_tolerance:.2e}) reached in {int(iterations)}/{int(max_solving_iterations)} iterations."
                )

    def get_rel_delta_psit(
        self, delta_current: np.ndarray, profiles: object, vgreen: np.ndarray
    ) -> float:
        """
        Estimate the relative core-region flux perturbation induced by a
        requested coil current change.

        This function computes the magnitude of the poloidal flux perturbation
        Δψ generated by a proposed change in coil currents, and expresses it
        relative to the magnitude of the existing tokamak flux.

        The induced flux perturbation is computed using the coil Green's
        functions:

            Δψ(R, Z) = Σ_i ΔI_i G_i(R, Z)

        where:
            ΔI_i       : requested current change in coil i
            G_i(R, Z)  : Green's function of coil i
            (R, Z)     : spatial grid coordinates

        The relative change metric is then defined as:

            rel_delta = || Δψ_core ||₂
                        --------------------------
                        || ψ_tokamak ||₂ + ε

        where:
            ψ_tokamak  : current total flux field
            Δψ_core    : Δψ restricted to the plasma core
            ||·||₂     : Euclidean (L2) norm
            ε          : small regularisation constant (1e-6)

        If a diverted core mask is available, only the plasma core region
        contributes to the numerator. Otherwise, the full domain is used.

        Parameters
        ----------
        delta_current : np.ndarray
            One-dimensional array of requested coil current changes.
            Shape (n_coils,).
        profiles : object
            Profiles object providing the plasma core mask via
            ``profiles.diverted_core_mask``, if available.
        vgreen : np.ndarray
            Array of coil Green's functions.
            Shape (n_coils, Nx, Ny), where each slice
            `vgreen[i]` corresponds to the flux response
            of coil i per unit current.

        Returns
        -------
        rel_delta_psit : float
            Dimensionless estimate of the relative magnitude of the
            induced flux perturbation.

        Notes
        -----
        • This quantity measures how large the requested current update is
        in terms of its effect on the plasma core flux.

        • It is typically used to:
            - Control step sizes in inverse solves,
            - Enforce trust-region constraints,
            - Prevent excessively large coil updates,
            - Provide stabilisation in iterative current optimisation.

        • The denominator is computed over the full domain
        (not masked), matching the current implementation.
        """

        # ------------------------------------------------------------
        # Determine the spatial mask.
        # If a diverted core mask exists, restrict computation to the
        # plasma core. Otherwise, use the full computational domain.
        # ------------------------------------------------------------
        if hasattr(profiles, "diverted_core_mask"):
            if profiles.diverted_core_mask is not None:
                core_mask = np.copy(profiles.diverted_core_mask)
            else:
                core_mask = np.ones_like(self.eqR)
        else:
            core_mask = np.ones_like(self.eqR)

        # ------------------------------------------------------------
        # Compute the flux perturbation induced by the requested
        # coil current changes.
        #
        # Mathematical form:
        #
        #   Δψ(R,Z) = Σ_i ΔI_i * G_i(R,Z)
        #
        # where:
        #   ΔI_i        = delta_current[i]
        #   G_i(R,Z)    = vgreen[i, :, :]
        #
        # Broadcasting structure:
        #   delta_current[:, None, None]   → shape (n_coils, 1, 1)
        #   vgreen                         → shape (n_coils, Nx, Ny)
        #   core_mask[None, :, :]          → shape (1, Nx, Ny)
        #
        # After multiplication and summation over axis=0,
        # we obtain Δψ over the grid (Nx, Ny).
        # ------------------------------------------------------------
        rel_delta_psit = np.linalg.norm(
            np.sum(
                delta_current[:, np.newaxis, np.newaxis]
                * vgreen
                * core_mask[np.newaxis],
                axis=0,
            )
        )

        # ------------------------------------------------------------
        # Normalise by the magnitude of the existing tokamak flux.
        #
        # This produces a dimensionless relative change:
        #
        #   rel = || Δψ_core ||₂ / || ψ_tokamak ||₂
        #
        # A small epsilon (1e-6) prevents division by zero.
        # ------------------------------------------------------------
        rel_delta_psit /= np.linalg.norm(self.tokamak_psi) + 1e-6

        return rel_delta_psit

    def get_rel_delta_psi(
        self, new_psi: np.ndarray, previous_psi: np.ndarray, profiles: object
    ) -> float:
        """
        Compute the relative change between two flux states in the plasma core.

        This function measures the relative difference between two poloidal
        flux fields, restricted to the plasma core region. It is used as a
        convergence and stability metric in both forward and inverse solves.

        The relative change is defined as:

            rel_delta = || (ψ_new − ψ_old) * M ||₂
                        ---------------------------------
                        || (ψ_new + ψ_old) * M ||₂

        where:
            ψ_new, ψ_old : flattened flux vectors
            M            : binary core-region mask
            ||·||₂       : Euclidean (L2) norm

        The mask ensures that only the plasma core region contributes
        to the norm. If no core mask is available, the full domain is used.

        This symmetric normalisation (using ψ_new + ψ_old in the denominator)
        prevents bias when one field is small and provides a scale-invariant
        measure of change.

        Parameters
        ----------
        new_psi : np.ndarray
            Flattened array of the updated poloidal flux values.
        previous_psi : np.ndarray
            Flattened array of the previous poloidal flux values.
            Must be the same shape as `new_psi`.
        profiles : object
            Profiles object used to obtain the plasma core mask
            (``profiles.diverted_core_mask`` if available, otherwise the entire
            computational domain is used).

        Returns
        -------
        rel_delta_psit : float
            Relative L2 change between the two flux fields
            restricted to the plasma core region.

        Notes
        -----
        • If `profiles.diverted_core_mask` is None or not present,
          the relative change is computed over the full domain.

        • This quantity is dimensionless.

        • Used to:
            - Detect convergence of forward solves
            - Limit coil-induced flux changes in inverse solves
            - Control damping and adaptive tolerances
        """

        # ------------------------------------------------------------
        # Determine which spatial region to use for the norm.
        # If a diverted core mask exists, use it to restrict the
        # comparison to the plasma core region.
        # Otherwise, use the full computational domain.
        # ------------------------------------------------------------
        if hasattr(profiles, "diverted_core_mask"):
            if profiles.diverted_core_mask is not None:
                # Use provided plasma core mask
                core_mask = np.copy(profiles.diverted_core_mask)
            else:
                # No mask defined → use entire domain
                core_mask = np.ones_like(self.eqR)
        else:
            # profiles has no mask attribute → use entire domain
            core_mask = np.ones_like(self.eqR)

        # Flatten mask to match flattened psi vectors
        core_mask = core_mask.reshape(-1)

        # ------------------------------------------------------------
        # Compute masked L2 norm of the difference
        # This measures absolute change in the selected region.
        # ------------------------------------------------------------
        rel_delta_psit = np.linalg.norm((new_psi - previous_psi) * core_mask)

        # ------------------------------------------------------------
        # Normalise by symmetric magnitude measure:
        # || (ψ_new + ψ_old) * mask ||₂
        #
        # This makes the metric scale-invariant and symmetric
        # with respect to the two fields.
        # ------------------------------------------------------------
        rel_delta_psit /= np.linalg.norm((new_psi + previous_psi) * core_mask)

        return rel_delta_psit

    def optimize_currents(
        self,
        eq: object,
        profiles: object,
        constrain: Inverse_optimizer,
        target_relative_tolerance: float,
        relative_psit_size: float = 1e-3,
        l2_reg: float | np.ndarray = 1e-12,
        verbose: bool = False,
        force_up_down_symmetric: bool = False,
    ) -> tuple[np.ndarray, float]:
        """
        Compute coil current updates using the full (plasma-aware) Jacobian.

        This routine builds the Jacobian of the magnetic constraint residual
        vector with respect to the control coil currents:

            A = d b / d I

        where:
            b  = constraint residual vector
            I  = control coil currents

        Unlike the simplified Green's-function approach (which assumes the
        plasma response is frozen), this method recomputes the full plasma
        equilibrium for each finite-difference perturbation of the control
        currents. Therefore the Jacobian includes:

            • Direct magnetic effect of coil current changes
            • Indirect effect via plasma response (GS equation)

        The Jacobian is constructed using forward finite differences:

            A[:, i] ≈ (b(I + δI_i) − b(I)) / δI_i

        Once A is constructed, the Newton step is computed by solving the
        Tikhonov-regularised least-squares problem:

            min || A ΔI + b0 ||² + ΔIᵀ R ΔI

        where:
            b0 = current constraint residual
            R  = regularisation matrix

        Without inequality limits, this is solved as an augmented
        least-squares system. If current or flux limits are active, a
        constrained quadratic optimisation routine is used instead.

        Parameters
        ----------
        eq : object
            Equilibrium object containing the current coil currents and
            ``plasma_psi``. Perturbed solves use auxiliary copies, but the baseline
            forward solve updates ``eq`` in-place.
        profiles : object
            Profiles object providing the plasma properties required to solve the
            forward Grad–Shafranov problem.
        constrain : Inverse_optimizer
            Defines the control coils, the constraint residual vector b, the loss
            function and any optional current or flux limits.
        target_relative_tolerance : float
            Forward GS tolerance used when recomputing equilibria
            for each Jacobian column.
        relative_psit_size : float, optional
            Target relative change in tokamak flux used to scale the
            finite-difference perturbations δI. A zero component in the
            preliminary current step is replaced by a response-based fallback.
            Ensures perturbations are neither too small (noise-dominated)
            nor too large (nonlinear).

        l2_reg : float or np.ndarray, optional
            Tikhonov regularisation factor. If a float, isotropic regularisation;
            if an array, per-coil regularisation weights.
        verbose : bool, optional
            If True, prints progress during Jacobian construction.
        force_up_down_symmetric : bool, optional
            If True, enforce up-down symmetry in the baseline and perturbed
            forward solves used to construct the full Jacobian.

        Returns
        -------
        Newton_delta_current : np.ndarray
            Optimal Newton update for control coil currents.
        loss : float
            Norm of the constraint residual after applying the
            computed Newton step (predicted reduction).

        Raises
        ------
        ValueError
            If `relative_psit_size` is not finite and positive, or if the
            preliminary current step, its flux response or the response of any
            control coil is non-finite (or zero for a coil with no preliminary step).

        Notes
        -----
        • Computational cost scales with number of control coils
          because one full GS solve is required per column.
        • Provides quadratic convergence when close to solution.
        • Intended to be used only when already near equilibrium.
        """

        # ------------------------------------------------------------
        # Allocate storage for full Jacobian A = db/dI
        # Rows: constraint residual components
        # Columns: control coils
        # ------------------------------------------------------------
        self.dbdI = np.zeros((np.size(constrain.b), constrain.n_control_coils))

        # dummy vector used to isolate individual coil perturbations
        self.dummy_current = np.zeros(constrain.n_control_coils)

        # dummy vector used to isolate individual coil perturbations
        full_current_vec = np.copy(eq.tokamak.current_vec)

        # ------------------------------------------------------------
        # Ensure equilibrium is fully converged before building Jacobian
        # ------------------------------------------------------------
        self.forward_solve(
            eq=eq,
            profiles=profiles,
            target_relative_tolerance=target_relative_tolerance,
            force_up_down_symmetric=force_up_down_symmetric,
            suppress=True,
        )

        # compute initial constraint residual and a first current update
        # (used only to determine appropriate finite-difference scale)
        delta_current, loss = constrain.optimize_currents(
            eq=eq,
            profiles=profiles,
            full_currents_vec=full_current_vec,
            trial_plasma_psi=eq.plasma_psi,
            l2_reg=1e-12,
        )

        # store baseline constraint residual
        b0 = np.copy(constrain.b)

        # ------------------------------------------------------------
        # Scale the preliminary perturbation, then replace any exactly zero
        # components with a response-based finite-difference step.
        # ------------------------------------------------------------
        if not np.isfinite(relative_psit_size) or relative_psit_size <= 0:
            raise ValueError("relative_psit_size must be finite and greater than zero.")
        if not np.all(np.isfinite(delta_current)):
            raise ValueError(
                "Cannot build full inverse Jacobian from a non-finite preliminary "
                "current step."
            )

        control_vgreen = eq._vgreen[constrain.control_mask]
        rel_delta_psit = self.get_rel_delta_psit(
            delta_current, profiles, control_vgreen
        )
        if not np.isfinite(rel_delta_psit):
            raise ValueError(
                "Cannot build full inverse Jacobian from a non-finite flux response."
            )
        if rel_delta_psit > 0:
            delta_current *= min(1, relative_psit_size / rel_delta_psit)

        zero_components = np.flatnonzero(delta_current == 0)
        target_column_response = relative_psit_size / np.sqrt(constrain.n_control_coils)
        for i in zero_components:
            unit_current = np.copy(self.dummy_current)
            unit_current[i] = 1.0
            response_per_amp = self.get_rel_delta_psit(
                unit_current, profiles, control_vgreen
            )
            if not np.isfinite(response_per_amp) or response_per_amp <= 0:
                raise ValueError(
                    "Cannot build full inverse Jacobian: control coil "
                    f"{i} has zero or non-finite core flux response."
                )
            delta_current[i] = target_column_response / response_per_amp

        # ============================================================
        # Build Jacobian via finite differences
        # ============================================================
        for i in range(constrain.n_control_coils):
            if verbose:
                print(
                    f" - calculating derivatives for coil {i + 1}/{constrain.n_control_coils}"
                )

            # construct perturbation affecting only coil i
            currents = np.copy(self.dummy_current)
            currents[i] = 1.0 * delta_current[i]

            # rebuild full current vector including uncontrolled coils
            currents = full_current_vec + constrain.rebuild_full_current_vec(currents)

            # create auxiliary equilibrium to avoid overwriting main one
            self.eq2 = eq.create_auxiliary_equilibrium()
            self.eq2.tokamak.set_all_coil_currents(currents)

            # solve forward GS for perturbed currents
            self.forward_solve(
                eq=self.eq2,
                profiles=profiles,
                target_relative_tolerance=target_relative_tolerance,
                force_up_down_symmetric=force_up_down_symmetric,
                suppress=True,
            )

            # Rebuild only the perturbed residual. Solving for a current update
            # here is unnecessary and may invoke the constrained CVXPY route.
            constrain.build_plasma_vals(trial_plasma_psi=self.eq2.plasma_psi)
            constrain.build_lsq(currents)

            # finite-difference derivative column
            self.dbdI[:, i] = (constrain.b - b0) / delta_current[i]

        # ============================================================
        # Construct regularisation matrix
        # ============================================================
        if isinstance(l2_reg, float):
            reg_matrix = l2_reg * np.eye(constrain.n_control_coils)
        else:
            reg_matrix = np.diag(l2_reg)

        # ============================================================
        # Solve regularised Newton system
        # ============================================================

        # if inequality constraints are active, use quadratic solver
        if (
            constrain.coil_current_limits is not None
            or constrain.psi_norm_limits is not None
        ):
            Newton_delta_current, loss = constrain.optimize_currents_quadratic(
                eq, profiles, full_current_vec, reg_matrix, A=self.dbdI, b=-b0
            )

        # otherwise solve the augmented regularised least-squares system
        else:
            Newton_delta_current = _solve_regularized_lstsq(
                self.dbdI, -b0, np.diag(reg_matrix)
            )
            loss = np.linalg.norm(b0 + np.dot(self.dbdI, Newton_delta_current))

        return Newton_delta_current, loss

    def inverse_solve(
        self,
        eq: object,
        profiles: object,
        constrain: Inverse_optimizer,
        target_relative_tolerance: float,
        target_relative_psit_update: float = 1e-3,
        max_solving_iterations: int = 100,
        max_iter_per_update: int = 5,
        max_iter_close: int = 50,
        Picard_handover: float = 0.15,
        step_size: float = 2.5,
        scaling_with_n: float = -1.0,
        target_relative_unexplained_residual: float = 0.3,
        max_n_directions: int = 16,
        clip: float = 10,
        max_rel_update_size: float = 0.15,
        threshold_val: float = 0.18,
        l2_reg: float | np.ndarray = 1e-9,
        forward_tolerance_increase: float = 100,
        max_rel_psit: float = 0.02,
        damping_factor: float = 0.995,
        adaptive_psit_cap: bool = True,
        use_full_Jacobian: bool = True,
        full_jacobian_handover: list[float] = [1e-5, 7e-3],
        l2_reg_fj: float = 1e-8,
        force_up_down_symmetric: bool = False,
        newton_polish: bool | None = None,
        verbose: bool = False,
        suppress: bool = False,
    ) -> None:
        """Inverse solver for static free-boundary Grad–Shafranov equilibria.

        This routine solves a coupled inverse problem:

            • Unknowns:
                - Control coil currents
                - Plasma poloidal flux (plasma_psi)

            • Constraints:
                - Magnetic constraints provided via `constrain`
                - Grad–Shafranov equation consistency
                - Target plasma profiles (via `profiles`)

        The algorithm alternates between:
            (1) Updating coil currents to better satisfy magnetic constraints.
            (2) Performing a forward GS solve to update plasma_psi for the new currents.

        Two Jacobian models are available for the current update:
            - Green's function Jacobian (plasma fixed)
            - Full Jacobian (plasma response included)

        Convergence requires BOTH:
            • GS residual < target_relative_tolerance
            • Relative tokamak flux update < target_relative_psit_update

        The solve is therefore a nonlinear block-iterative scheme coupling:
            - Coil optimisation
            - Forward equilibrium solve

        Upon success:
            • eq.plasma_psi contains the converged plasma flux
            • eq.tokamak currents contain the converged coil currents

        Parameters
        ----------
        eq : object
            Equilibrium object containing the tokamak geometry and coil system:
            ``eq.tokamak`` holds the coil currents and ``eq.plasma_psi`` holds the
            plasma poloidal flux. This object is updated in-place.
        profiles : object
            Profiles object specifying the desired plasma profiles (total plasma
            current, pressure p(psi) and F(psi)), which define the toroidal
            current density Jtor(psi).
        constrain : Inverse_optimizer
            Defines which coils are controllable, the magnetic constraints to be
            satisfied and the loss function measuring constraint violation.

        target_relative_tolerance : float
            Target relative tolerance for the GS residual.
            The forward GS problem must satisfy this tolerance
            for the inverse problem to be considered solved.

        target_relative_psit_update : float, optional (default=1e-3)
            Maximum allowed relative change in tokamak flux (in the plasma core)
            between successive inverse iterations.
            Acts as a stability criterion.

        max_solving_iterations : int, optional (default=100)
            Maximum number of outer inverse iterations.

        max_iter_per_update : int, optional (default=5)
            Maximum number of forward GS iterations performed after each
            coil current update.

        max_iter_close : int, optional (default=50)
            Maximum number of forward GS iterations after each coil current
            update once the solve is close to convergence (coil updates and
            residual both small). For vertically unstable plasmas, long
            forward solves at fixed coil currents let the plasma drift and
            waste residual evaluations: use 1 (with max_iter_per_update=1).

        Picard_handover : float, optional (default=0.15)
            Relative residual threshold above which Picard iteration
            is used instead of Newton–Krylov in the forward solve.

        step_size : float, optional (default=2.5)
            Scaling of exploratory steps in the forward nonlinear solve.
            Expressed in units of the residual norm.

        scaling_with_n : float, optional (default=-1.0)
            Additional scaling factor applied to exploratory steps:
                (1 + iteration_number)**scaling_with_n

        target_relative_unexplained_residual : float, optional (default=0.3)
            Forward solver termination criterion based on how much
            of the residual can be explained by current search directions.

        max_n_directions : int, optional (default=16)
            Maximum number of search directions used in forward solve.

        clip : float, optional (default=10)
            Maximum update magnitude allowed per direction
            (in units of exploratory finite-difference step).

        max_rel_update_size : float, optional (default=0.15)
            Maximum allowed relative update to plasma_psi in forward solve.
            If exceeded, the update is rescaled.

        threshold_val : float, optional (default=0.18)
            Threshold relative GS residual below which the solver
            switches to more conservative update logic.

        l2_reg : float or np.ndarray, optional (default=1e-9)
            L2 regularisation factor applied when using the Green’s
            function Jacobian (simplified current optimisation).
            If array, must match number of control coils.

        forward_tolerance_increase : float, optional (default=100)
            Controls how tightly the forward problem is solved
            relative to the size of the coil-induced flux change.
            Smaller flux changes trigger tighter forward tolerances.

        max_rel_psit : float, optional (default=0.02)
            Maximum relative change in tokamak flux allowed
            due to coil current updates.
            Used as a step limiter.

        damping_factor : float, optional (default=0.995)
            Exponential damping applied to allowed tokamak flux change
            across iterations:
                allowed_change *= damping_factor**iteration

        adaptive_psit_cap : bool, optional (default=True)
            Close to the solution, cap each coil-current update so that the
            relative change of the tokamak flux does not exceed the mean of the
            last six updates. This makes the updates shrink progressively. If
            False, the cap is `max_rel_psit` throughout. Vertically unstable
            plasmas (e.g. strongly elongated, shape-constrained cases) need the
            coils to keep acting until the plasma has converged: use False,
            together with Picard_handover=0, max_iter_per_update=1,
            damping_factor=1, a large max_rel_psit and a large
            max_rel_update_size.

        use_full_Jacobian : bool, optional (default=True)
            If True, enables switching to full Jacobian optimisation
            when sufficiently close to convergence.

        full_jacobian_handover : list[float], optional (default=[1e-5, 7e-3])
            Two thresholds:
                [GS_residual_threshold, tokamak_flux_update_threshold]
            Below these values, the solver switches to full Jacobian mode.

        l2_reg_fj : float, optional (default=1e-8)
            L2 regularisation factor applied when using the full Jacobian.

        force_up_down_symmetric : bool, optional (default=False)
            If True, projects the initial plasma flux and enforces up-down
            symmetry in all main and full-Jacobian forward solves.

        newton_polish : bool or None, optional (default=None)
            If the coil-current iterations end above the target tolerance,
            finish the plasma at the final coil currents with the
            Newton–Krylov stage of `forward_solve` (needs a smooth residual,
            i.e. ``profiles.edge_smoothing``). The iterations themselves never
            use it. None turns it on exactly when ``profiles.edge_smoothing``
            is True.

        verbose : bool, optional (default=False)
            If True, prints iteration progress and diagnostic information.

        suppress : bool, optional (default=False)
            If True, suppresses all output (overrides verbose).

        Raises
        ------
        RuntimeError
            If the GS residual cannot be computed for the initial plasma_psi and
            coil currents.

        Notes
        -----
        • The solution is written in-place into ``eq.plasma_psi`` and the
          ``eq.tokamak`` coil currents.
        • The method is a nonlinear block-iterative inverse solver.
        • Early iterations use a frozen-plasma approximation
          for robustness and efficiency.
        • Close to convergence, the full Jacobian is used
          for quadratic-like convergence.
        • For diverted equilibria, current updates are automatically
          resized to prevent loss of X-points or O-points.
        """

        # suppress overrides verbose output
        if suppress:
            verbose = False

        if force_up_down_symmetric:
            eq.plasma_psi = 0.5 * (eq.plasma_psi + eq.plasma_psi[:, ::-1])

        if verbose:
            print("-----")
            print("Inverse static solve starting...")

        # iteration counters and damping initialisation
        iterations = 0
        damping = 1

        # track history of relative tokamak flux updates
        self.rel_psit_updates = [max_rel_psit]
        previous_rel_delta_psit = 1

        # track constraint loss history
        self.constrain_loss = []

        # whether to enforce checks that preserve X-point / O-point topology
        check_core_mask = False

        # copy full current vector (includes controlled and uncontrolled coils)
        full_currents_vec = np.copy(eq.tokamak.current_vec)

        # compute tokamak flux contribution from coils
        self.tokamak_psi = eq.tokamak.getPsitokamak(vgreen=eq._vgreen)

        # precompute Green's functions etc. needed for current optimisation
        constrain.prepare_for_solve(eq)

        check_equilibrium = False

        # ------------------------------------------------------------
        # Compute initial GS residual for current plasma + coil state
        # ------------------------------------------------------------
        try:
            GS_residual = self.F_function(
                tokamak_psi=self.tokamak_psi.reshape(-1),
                plasma_psi=eq.plasma_psi.reshape(-1),
                profiles=profiles,
            )
            if verbose:
                print(
                    "Successfully computed GS residual using initial plasma_psi and tokamak_psi guesses."
                )
            rel_change_full, del_psi = self.relative_del_residual(
                GS_residual, eq.plasma_psi
            )
            if rel_change_full < threshold_val:
                check_equilibrium = True
            if profiles.diverted_core_mask is not None:
                check_core_mask = True
        except Exception as e:
            raise RuntimeError(
                "FAILED to compute GS residual. Try modifying initial guess for plasma_psi or change some coil currents."
            ) from e

        if verbose:
            print(f"Initial relative error = {rel_change_full:.2e}")
            print("-----")

        # ============================================================
        # Main inverse iteration loop
        # ============================================================
        while (
            (rel_change_full > target_relative_tolerance)
            + (previous_rel_delta_psit > target_relative_psit_update)
        ) * (iterations < max_solving_iterations):
            if verbose:
                print("Iteration: " + str(iterations))

            # --------------------------------------------------------
            # Parameter selection depending on proximity to solution
            # --------------------------------------------------------
            if check_equilibrium:
                # adaptive restriction on tokamak flux update
                if adaptive_psit_cap:
                    this_max_rel_psit = np.mean(self.rel_psit_updates[-6:])
                else:
                    this_max_rel_psit = 1.0 * max_rel_psit
                this_max_rel_update_size = 1.0 * max_rel_update_size

                # regularisation scaling
                if type(l2_reg) == float:
                    this_l2_reg = 1.0 * l2_reg
                else:
                    this_l2_reg = np.array(l2_reg)

                # allow deeper forward solves when close to convergence
                if (previous_rel_delta_psit < target_relative_psit_update) * (
                    rel_change_full < 50 * target_relative_tolerance
                ):
                    # use more iterations if 'close to solution'
                    this_max_iter_per_update = max_iter_close
                else:
                    this_max_iter_per_update = 1.0 * max_iter_per_update
            else:
                # early phase: allow larger exploratory steps
                this_max_rel_psit = False
                this_max_rel_update_size = max(max_rel_update_size, 0.3)
                this_max_iter_per_update = 1

                # reduce regularisation in early exploratory phase
                if type(l2_reg) == float:
                    this_l2_reg = 1e-4 * l2_reg
                else:
                    this_l2_reg = 1e-4 * np.array(l2_reg)

            # --------------------------------------------------------
            # Choose Jacobian model for coil current optimisation
            # --------------------------------------------------------

            # use full derivative including plasma response
            if (
                use_full_Jacobian
                * (rel_change_full < full_jacobian_handover[0])
                * (previous_rel_delta_psit < full_jacobian_handover[1])
            ):
                if verbose:
                    print(
                        "Using full Jacobian (of constraints wrt coil currents) to optimsise currents."
                    )

                # use complete Jacobian: psi_plasma changes with the coil currents
                delta_current, loss = self.optimize_currents(
                    eq=eq,
                    profiles=profiles,
                    constrain=constrain,
                    target_relative_tolerance=target_relative_tolerance,
                    relative_psit_size=this_max_rel_psit,
                    l2_reg=l2_reg_fj,
                    force_up_down_symmetric=force_up_down_symmetric,
                    verbose=verbose,
                )
            # use Green's functions (plasma frozen approximation)
            else:
                if verbose:
                    print(
                        "Using simplified Green's Jacobian (of constraints wrt coil currents) to optimise the currents."
                    )
                # use Greens as Jacobian: i.e. psi_plasma is assumed fixed
                delta_current, loss = constrain.optimize_currents(
                    eq=eq,
                    profiles=profiles,
                    full_currents_vec=full_currents_vec,
                    trial_plasma_psi=eq.plasma_psi,
                    l2_reg=this_l2_reg,
                )
            self.constrain_loss.append(loss)

            # --------------------------------------------------------
            # Estimate impact of current update on tokamak flux
            # --------------------------------------------------------
            rel_delta_psit = self.get_rel_delta_psit(
                delta_current, profiles, eq._vgreen[constrain.control_mask]
            )

            # apply damping and cap relative flux change
            if this_max_rel_psit:
                # resize update to the control currents so to limit the relative change of the tokamak flux to this_max_rel_psit
                damping *= damping_factor
                adj_factor = damping * min(1, this_max_rel_psit / rel_delta_psit)
            else:
                adj_factor = 1.0
            delta_current *= adj_factor
            previous_rel_delta_psit = rel_delta_psit * adj_factor

            # --------------------------------------------------------
            # Optional topology preservation for diverted plasmas
            # --------------------------------------------------------
            if check_core_mask:
                # make sure that the update of the control currents does not cause a loss of the Opoint or of the Xpoints
                delta_tokamak_psi = np.sum(
                    delta_current[:, np.newaxis, np.newaxis]
                    * eq._vgreen[constrain.control_mask],
                    axis=0,
                ).reshape(-1)

                resize = True
                n_shrinks = 0
                scale = 1.0
                # largest step size for which the GS residual could be evaluated
                # (O-point found) even though no X-point was kept
                largest_evaluable_scale = None
                while resize and (n_shrinks < self.max_step_shrinks):
                    try:
                        GS_residual = self.F_function(
                            tokamak_psi=self.tokamak_psi.reshape(-1)
                            + delta_tokamak_psi,
                            plasma_psi=eq.plasma_psi.reshape(-1),
                            profiles=profiles,
                        )
                        if len(profiles.xpt):
                            # The update is approved:
                            resize = False
                        elif largest_evaluable_scale is None:
                            largest_evaluable_scale = 1.0 * scale
                    except Exception:
                        pass

                    if resize:
                        if verbose:
                            print("Resizing of the control current update triggered!")
                        delta_current *= 0.75
                        delta_tokamak_psi *= 0.75
                        previous_rel_delta_psit *= 0.75
                        scale *= 0.75
                        n_shrinks += 1

                if resize:
                    # no step size keeps both O- and X-points: stop resizing
                    # (the forward solve below re-evaluates the profiles)
                    if largest_evaluable_scale is not None:
                        # the O-point survives but the X-point does not, for any
                        # step size (e.g. a limited target): accept the largest such step
                        restore = largest_evaluable_scale / scale
                        delta_current *= restore
                        delta_tokamak_psi *= restore
                        previous_rel_delta_psit *= restore
                        msg = (
                            "no step size of the control current update keeps an X-point; "
                            "accepting the largest step that keeps the O-point (plasma becomes limited)."
                        )
                    else:
                        # the O-point is lost for every step size: skip the update.
                        # previous_rel_delta_psit is set back to the size of the
                        # rejected update, so that the skipped update is not
                        # mistaken for convergence of the coil currents
                        delta_current *= 0.0
                        delta_tokamak_psi *= 0.0
                        previous_rel_delta_psit /= scale
                        msg = "no step size of the control current update keeps an O-point; the update is skipped."
                    warn(
                        f"Inverse solve: after {n_shrinks} reductions, {msg}",
                        RuntimeWarning,
                        stacklevel=2,
                    )

            self.rel_psit_updates.append(previous_rel_delta_psit)

            # --------------------------------------------------------
            # Apply coil current update
            # --------------------------------------------------------
            full_currents_vec += constrain.rebuild_full_current_vec(delta_current)
            eq.tokamak.set_all_coil_currents(full_currents_vec)
            if verbose:
                print(
                    f"Change in coil currents (being controlled): {[f'{val:.2e}' for val in delta_current]}"
                )
                print(f"Constraint losses = {loss:.2e}")
                print(
                    f"Relative update of tokamak psi (in plasma core): {previous_rel_delta_psit:.2e}"
                )

            # --------------------------------------------------------
            # Choose tolerance for forward solve
            # --------------------------------------------------------
            if previous_rel_delta_psit < target_relative_psit_update:
                tolerance = 1.0 * target_relative_tolerance
                this_max_rel_update_size = 50
            else:
                tolerance = max(
                    min(previous_rel_delta_psit / forward_tolerance_increase, 1e-3),
                    target_relative_tolerance,
                )

            # --------------------------------------------------------
            # Forward GS solve with updated currents
            # --------------------------------------------------------
            if verbose:
                print(f"Handing off to forward solve (with updated currents).")

            self.forward_solve(
                eq,
                profiles,
                target_relative_tolerance=tolerance,
                max_solving_iterations=this_max_iter_per_update,
                Picard_handover=Picard_handover,
                step_size=step_size,
                scaling_with_n=scaling_with_n,
                target_relative_unexplained_residual=target_relative_unexplained_residual,
                max_n_directions=max_n_directions,
                clip=clip,
                verbose=False,
                max_rel_update_size=this_max_rel_update_size,
                force_up_down_symmetric=force_up_down_symmetric,
                suppress=True,
                # the inverse loop alternates coil updates with a few plasma
                # iterations: a full Newton finish of the plasma at every coil
                # update stalls the coil optimisation
                newton_polish=False,
            )

            # updated GS residual
            rel_change_full = 1.0 * self.relative_change
            iterations += 1

            if verbose:
                print(f"Relative error =  {rel_change_full:.2e}")
                print("-----")

            # update equilibrium proximity flag
            if rel_change_full < threshold_val:
                check_equilibrium = True
            else:
                check_equilibrium = False

        # ============================================================
        # Newton–Krylov finish of the plasma at the final coil currents
        # (smooth residuals only, see forward_solve)
        # ============================================================
        if newton_polish is None:
            newton_polish = bool(getattr(profiles, "edge_smoothing", False))
        if newton_polish and (rel_change_full > target_relative_tolerance):
            self.forward_solve(
                eq,
                profiles,
                target_relative_tolerance=target_relative_tolerance,
                max_solving_iterations=1,
                suppress=True,
                newton_polish=True,
            )
            rel_change_full = 1.0 * self.relative_change

        # ============================================================
        # Final reporting
        # ============================================================
        if not suppress:
            if rel_change_full > target_relative_tolerance:
                print(
                    f"Inverse static solve DID NOT CONVERGE. Tolerance {rel_change_full:.2e} (vs. requested {target_relative_tolerance}) reached in {int(iterations)}/{int(max_solving_iterations)} iterations."
                )
            else:
                print(
                    f"Inverse static solve SUCCESS. Tolerance {rel_change_full:.2e} (vs. requested {target_relative_tolerance}) reached in {int(iterations)}/{int(max_solving_iterations)} iterations."
                )

    def solve(
        self,
        eq: object,
        profiles: object,
        constrain: Inverse_optimizer | None = None,
        target_relative_tolerance: float = 1e-5,
        target_relative_psit_update: float = 1e-3,
        max_solving_iterations: int = 100,
        max_iter_per_update: int = 5,
        max_iter_close: int = 50,
        Picard_handover: float = 0.1,
        step_size: float = 2.5,
        scaling_with_n: float = -1.0,
        target_relative_unexplained_residual: float = 0.3,
        max_n_directions: int = 16,
        clip: float = 10,
        max_rel_update_size: float = 0.15,
        l2_reg: float | np.ndarray = 1e-9,
        forward_tolerance_increase: float = 100,
        max_rel_psit: float = 0.01,
        damping_factor: float = 0.98,
        adaptive_psit_cap: bool = True,
        use_full_Jacobian: bool = True,
        full_jacobian_handover: list[float] = [1e-5, 7e-3],
        l2_reg_fj: float = 1e-8,
        force_up_down_symmetric: bool = False,
        verbose: bool = False,
        suppress: bool = False,
    ) -> None:
        """
        Unified entry point for solving Grad–Shafranov problems
        (forward or inverse).

        This method dispatches to either:

            • forward_solve   — fixed coil currents, solve for plasma equilibrium
            • inverse_solve   — adjust control coil currents to satisfy magnetic constraints

        The mode is determined by the `constrain` argument:

            constrain is None      → Forward equilibrium solve
            constrain is provided  → Inverse free-boundary optimisation

        ------------------------------------------------------------------------
        FORWARD MODE (constrain=None)
        ------------------------------------------------------------------------

        Solves the nonlinear free-boundary Grad–Shafranov equation:

            F(ψ, I) = 0

        for the plasma poloidal flux ψ, with fixed coil currents I.

        The solve terminates when the relative GS residual falls below
        `target_relative_tolerance` or when `max_solving_iterations` is reached.

        The result is written in-place into:
            eq.plasma_psi


        ------------------------------------------------------------------------
        INVERSE MODE (constrain provided)
        ------------------------------------------------------------------------

        Solves the PDE-constrained optimisation problem:

            min_I  ½ || b(ψ(I), I) ||²
            subject to   F(ψ(I), I) = 0

        where:
            ψ = plasma flux
            I = control coil currents
            b = magnetic constraint residual vector

        The algorithm alternates between:
            (1) Optimising control coil currents
            (2) Performing forward GS solves to update plasma response

        Convergence requires BOTH:
            • GS residual < target_relative_tolerance
            • Relative tokamak flux update < target_relative_psit_update

        Upon convergence:
            eq.plasma_psi contains the final plasma solution
            eq.tokamak contains the optimised coil currents


        Parameters
        ----------
        eq : object
            Equilibrium object containing the tokamak geometry and coils, the
            current coil currents and the current plasma flux (initial guess).
            Modified in-place.
        profiles : object
            Profiles object defining the plasma profiles (pressure p(ψ), F(ψ) and
            total plasma current) used to compute the toroidal current density.
        constrain : Inverse_optimizer or None, optional
            If None, a forward equilibrium solve is performed. If provided, it
            specifies the control coils and magnetic constraints for inverse
            optimisation.

        target_relative_tolerance : float, optional (default=1e-5)
            Target relative GS residual tolerance for forward solves.
            In inverse mode, this is the required final equilibrium accuracy.

        target_relative_psit_update : float, optional (default=1e-3)
            (Inverse mode only)
            Maximum allowed relative change in tokamak flux between
            successive current updates.

        max_solving_iterations : int, optional (default=100)
            Maximum number of outer iterations.
            In forward mode: maximum GS iterations.
            In inverse mode: maximum inverse iterations.

        max_iter_per_update : int, optional (default=5)
            (Inverse mode only)
            Maximum forward GS iterations performed after each
            coil current update.

        max_iter_close : int, optional (default=50)
            (Inverse mode only)
            See `inverse_solve`. Use 1 for vertically unstable plasmas.

        Picard_handover : float, optional (default=0.1)
            Relative GS residual threshold above which Picard iteration
            is used instead of Newton–Krylov in forward solves.

        step_size : float, optional (default=2.5)
            Scaling factor for nonlinear update steps in forward solve.
            Expressed in units of residual norm.

        scaling_with_n : float, optional (default=-1.0)
            Additional scaling of nonlinear steps as:
                (1 + iteration_number)**scaling_with_n

        target_relative_unexplained_residual : float, optional (default=0.3)
            Forward solver termination criterion based on how much
            of the residual is explained by accumulated search directions.

        max_n_directions : int, optional (default=16)
            Maximum number of search directions in forward solve.

        clip : float, optional (default=10)
            Maximum update magnitude per search direction
            in forward solve.

        max_rel_update_size : float, optional (default=0.15)
            Maximum allowed relative change in plasma_psi per forward iteration.
            Updates exceeding this are rescaled.

        l2_reg : float or np.ndarray, optional (default=1e-9)
            (Inverse mode only)
            Tikhonov regularisation applied when using
            Green’s-function Jacobians for coil optimisation.

        forward_tolerance_increase : float, optional (default=100)
            (Inverse mode only)
            Controls how tightly forward problems are solved relative to
            the magnitude of coil-induced flux changes.

        max_rel_psit : float, optional (default=0.01)
            (Inverse mode only)
            Maximum allowed relative tokamak flux change due to
            a single coil current update.

        damping_factor : float, optional (default=0.98)
            (Inverse mode only)
            Exponential damping applied to the allowed tokamak flux change
            across iterations to encourage convergence.

        adaptive_psit_cap : bool, optional (default=True)
            (Inverse mode only)
            See `inverse_solve`. Set to False for vertically unstable plasmas.

        use_full_Jacobian : bool, optional (default=True)
            (Inverse mode only)
            If True, switches to full plasma-aware Jacobian when sufficiently
            close to convergence.

        full_jacobian_handover : list[float], optional (default=[1e-5, 7e-3])
            (Inverse mode only)
            Thresholds [GS_residual, tokamak_flux_update] below which
            full Jacobian optimisation is activated.

        l2_reg_fj : float, optional (default=1e-8)
            (Inverse mode only)
            Regularisation factor applied when full Jacobian is used.

        force_up_down_symmetric : bool, optional (default=False)
            If True, enforces up–down symmetry during forward solves.

        verbose : bool, optional (default=False)
            If True, prints iteration progress information.

        suppress : bool, optional (default=False)
            If True, suppresses all printed output.

        Notes
        -----
        • The solution is written in-place into ``eq.plasma_psi`` (and, in
          inverse mode only, the ``eq.tokamak`` coil currents).
        • This is the recommended high-level API for solving equilibria.
        • Forward mode solves a nonlinear free-boundary PDE.
        • Inverse mode solves a nonlinear PDE-constrained least-squares problem.
        • Internally dispatches to `forward_solve` or `inverse_solve`.
        """

        # ensure vectorised currents are in place in tokamak object
        eq.tokamak.getCurrentsVec()
        eq._separatrix_data_flag = False

        # ============================================================
        # Forward GS solve
        # ============================================================
        if constrain is None:
            self.forward_solve(
                eq=eq,
                profiles=profiles,
                target_relative_tolerance=target_relative_tolerance,
                max_solving_iterations=max_solving_iterations,
                Picard_handover=Picard_handover,
                step_size=step_size,
                scaling_with_n=scaling_with_n,
                target_relative_unexplained_residual=target_relative_unexplained_residual,
                max_n_directions=max_n_directions,
                clip=clip,
                verbose=verbose,
                max_rel_update_size=max_rel_update_size,
                force_up_down_symmetric=force_up_down_symmetric,
                suppress=suppress,
            )
        # ============================================================
        # Inverse GS solve
        # ============================================================
        else:
            self.inverse_solve(
                eq=eq,
                profiles=profiles,
                constrain=constrain,
                target_relative_tolerance=target_relative_tolerance,
                target_relative_psit_update=target_relative_psit_update,
                max_solving_iterations=max_solving_iterations,
                max_iter_per_update=max_iter_per_update,
                max_iter_close=max_iter_close,
                Picard_handover=Picard_handover,
                step_size=step_size,
                scaling_with_n=scaling_with_n,
                target_relative_unexplained_residual=target_relative_unexplained_residual,
                max_n_directions=max_n_directions,
                clip=clip,
                max_rel_update_size=max_rel_update_size,
                l2_reg=l2_reg,
                forward_tolerance_increase=forward_tolerance_increase,
                # forward_tolerance_increase_factor=forward_tolerance_increase_factor,
                max_rel_psit=max_rel_psit,
                damping_factor=damping_factor,
                adaptive_psit_cap=adaptive_psit_cap,
                full_jacobian_handover=full_jacobian_handover,
                use_full_Jacobian=use_full_Jacobian,
                l2_reg_fj=l2_reg_fj,
                force_up_down_symmetric=force_up_down_symmetric,
                verbose=verbose,
                suppress=suppress,
            )
