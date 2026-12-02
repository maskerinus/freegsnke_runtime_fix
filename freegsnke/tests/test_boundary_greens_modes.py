"""Tests for NKGSsolver(boundary_greens="limiter" | "lowrank").

Both modes evaluate the boundary flux from the plasma current inside the
limiter only ("lowrank" through a truncated SVD), adding any current found
outside the limiter exactly. Results must agree with the full Green's matrix
to round-off, and full solves must converge to the same equilibrium.
"""

from pathlib import Path

import numpy as np
import pytest

from freegsnke import GSstaticsolver, build_machine, equilibrium_update
from freegsnke.jtor_update import ConstrainPaxisIp

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_DIR = Path(__file__).resolve().parent / "baselines"
TEST_MACHINE_DIR = REPO_ROOT / "machine_configs" / "test"


@pytest.fixture(scope="module")
def tokamak():
    return build_machine.tokamak(
        active_coils_path=str(TEST_MACHINE_DIR / "active_coils.pickle"),
        passive_coils_path=str(TEST_MACHINE_DIR / "passive_coils.pickle"),
        limiter_path=str(TEST_MACHINE_DIR / "limiter.pickle"),
        wall_path=str(TEST_MACHINE_DIR / "wall.pickle"),
        magnetic_probe_path=str(TEST_MACHINE_DIR / "magnetic_probes.pickle"),
    )


@pytest.fixture(autouse=True)
def empty_cache():
    GSstaticsolver.clear_geometry_cache()
    yield
    GSstaticsolver.clear_geometry_cache()


def _equilibrium(tokamak):
    eq = equilibrium_update.Equilibrium(
        tokamak=tokamak, Rmin=0.1, Rmax=2.0, Zmin=-2.2, Zmax=2.2, nx=65, ny=65
    )
    profiles = ConstrainPaxisIp(eq, 8.1e3, 6.2e5, 0.5, alpha_m=1.8, alpha_n=1.2)
    eq.tokamak.set_coil_current("P6", 0)
    eq.tokamak["P6"].control = False
    eq.tokamak["Solenoid"].control = False
    eq.tokamak.set_coil_current("Solenoid", 15000)
    eq.tokamak.setControlCurrents(np.load(TEST_DATA_DIR / "test_controlCurrents.npy"))
    return eq, profiles


@pytest.fixture(scope="module")
def solved(tokamak):
    """A converged forward solve with the full Green's matrix, and its jtor."""
    eq, profiles = _equilibrium(tokamak)
    solver = GSstaticsolver.NKGSsolver(eq)
    solver.forward_solve(eq, profiles, target_relative_tolerance=1e-9, suppress=True)
    return eq, profiles, solver, np.copy(profiles.jtor)


def _flux(solver, jtor):
    solver.jtor = jtor
    return solver._calculate_boundary_flux()


def test_limiter_matrix_is_exactly_the_full_matrix_columns(solved):
    eq, _, full, _ = solved
    lim = GSstaticsolver.NKGSsolver(eq, boundary_greens="limiter")
    g_full = full.greenfunc.reshape(full.greenfunc.shape[0], -1)
    cells = lim._boundary_data["cells_in"]
    assert lim.greenfunc is None
    assert (
        g_full[:, cells].tobytes() == np.asarray(lim._boundary_data["G_in"]).tobytes()
    )


@pytest.mark.parametrize("mode,tol", [("limiter", 1e-14), ("lowrank", 1e-13)])
def test_boundary_flux_matches_full(solved, mode, tol):
    eq, _, full, jtor = solved
    reduced = GSstaticsolver.NKGSsolver(eq, boundary_greens=mode)
    ref = _flux(full, jtor)
    scale = np.max(np.abs(ref))
    assert np.max(np.abs(_flux(reduced, jtor) - ref)) <= tol * scale

    # plasma current outside the limiter must be accounted for exactly
    jtor_out = np.copy(jtor).reshape(-1)
    cells_out = reduced._boundary_data["cells_out"]
    picked = cells_out[np.random.default_rng(0).choice(len(cells_out), 20, False)]
    jtor_out[picked] = np.max(jtor)
    jtor_out = jtor_out.reshape(jtor.shape)
    ref_out = _flux(full, jtor_out)
    assert np.max(np.abs(_flux(reduced, jtor_out) - ref_out)) <= tol * np.max(
        np.abs(ref_out)
    )


@pytest.mark.parametrize("mode", ["limiter", "lowrank"])
def test_forward_solve_converges_to_same_equilibrium(tokamak, mode):
    eq_full, prof_full = _equilibrium(tokamak)
    GSstaticsolver.NKGSsolver(eq_full).forward_solve(
        eq_full, prof_full, target_relative_tolerance=1e-9, suppress=True
    )
    eq, profiles = _equilibrium(tokamak)
    solver = GSstaticsolver.NKGSsolver(eq, boundary_greens=mode)
    solver.forward_solve(eq, profiles, target_relative_tolerance=1e-9, suppress=True)

    assert solver.relative_change < 1e-9
    psi_range = np.ptp(eq_full.psi())
    assert np.max(np.abs(eq.psi() - eq_full.psi())) < 1e-8 * psi_range


def test_lowrank_is_low_rank_and_cached(solved):
    eq, _, _, _ = solved
    a = GSstaticsolver.NKGSsolver(eq, boundary_greens="lowrank", reuse_geometry=True)
    b = GSstaticsolver.NKGSsolver(eq, boundary_greens="lowrank", reuse_geometry=True)
    n_bndry = a.bndry_indices.shape[0]
    assert a.boundary_greens_rank < n_bndry
    assert a._boundary_data is b._boundary_data
    assert not a._boundary_data["Vt"].flags.writeable


def test_invalid_mode_and_combination(solved):
    eq, _, _, _ = solved
    with pytest.raises(ValueError):
        GSstaticsolver.NKGSsolver(eq, boundary_greens="fast")
    with pytest.raises(ValueError):
        GSstaticsolver.NKGSsolver(eq, boundary_greens="limiter", cache_greens=False)
