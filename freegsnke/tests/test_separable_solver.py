"""Tests for GSSeparableSolver and NKGSsolver(solver_type="separable").

The separable solver solves exactly the same discrete GS system as
GSLUSolver, by matrix decomposition, so answers must agree to round-off.
"""

from pathlib import Path

import numpy as np
import pytest

from freegsnke import GSstaticsolver, build_machine, equilibrium_update
from freegsnke.gs_solver import GSLUSolver, GSSeparableSolver
from freegsnke.jtor_update import ConstrainPaxisIp

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_DIR = Path(__file__).resolve().parent / "baselines"
TEST_MACHINE_DIR = REPO_ROOT / "machine_configs" / "test"


def _grid(nx, ny, Rmin=0.84, Rmax=2.54, Zmin=-1.6, Zmax=1.6):
    R1 = np.linspace(Rmin, Rmax, nx)
    Z1 = np.linspace(Zmin, Zmax, ny)
    return np.meshgrid(R1, Z1, indexing="ij")


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("shape", [(33, 65), (65, 65), (65, 33), (40, 71)])
def test_matches_lu_solver(order, shape):
    R, Z = _grid(*shape)
    lu = GSLUSolver(R, Z, order=order)
    sep = GSSeparableSolver(R, Z, order=order)
    rng = np.random.default_rng(0)
    for _ in range(3):
        rhs = rng.standard_normal(shape)
        x_lu = lu.solve(None, rhs)
        x_sep = sep.solve(None, rhs)
        assert np.max(np.abs(x_sep - x_lu)) <= 1e-10 * np.max(np.abs(x_lu))
    assert sep.order == order
    assert sep.condition_number < 100
    # the right-hand side is not modified
    rhs = rng.standard_normal(shape)
    rhs_copy = rhs.copy()
    sep.solve(None, rhs)
    np.testing.assert_array_equal(rhs, rhs_copy)


def test_rejects_unsupported_input():
    R, Z = _grid(33, 65)
    with pytest.raises(ValueError):
        GSSeparableSolver(R, Z, order=3)
    with pytest.raises(ValueError):
        GSSeparableSolver(R, Z[:, :-1])
    with pytest.raises(ValueError):
        GSSeparableSolver(R, Z, dtype=np.float32)


@pytest.fixture(scope="module")
def tokamak():
    return build_machine.tokamak(
        active_coils_path=str(TEST_MACHINE_DIR / "active_coils.pickle"),
        passive_coils_path=str(TEST_MACHINE_DIR / "passive_coils.pickle"),
        limiter_path=str(TEST_MACHINE_DIR / "limiter.pickle"),
        wall_path=str(TEST_MACHINE_DIR / "wall.pickle"),
        magnetic_probe_path=str(TEST_MACHINE_DIR / "magnetic_probes.pickle"),
    )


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


@pytest.mark.parametrize("boundary_greens", ["full", "lowrank"])
def test_forward_solve_matches_lu(tokamak, boundary_greens):
    GSstaticsolver.clear_geometry_cache()
    eq_lu, prof_lu = _equilibrium(tokamak)
    GSstaticsolver.NKGSsolver(eq_lu).forward_solve(
        eq_lu, prof_lu, target_relative_tolerance=1e-9, suppress=True
    )
    eq, profiles = _equilibrium(tokamak)
    solver = GSstaticsolver.NKGSsolver(
        eq,
        solver_type="separable",
        boundary_greens=boundary_greens,
        reuse_geometry=True,
    )
    solver.forward_solve(eq, profiles, target_relative_tolerance=1e-9, suppress=True)
    assert isinstance(solver.linear_GS_solver, GSSeparableSolver)
    assert solver.relative_change < 1e-9
    assert np.max(np.abs(eq.psi() - eq_lu.psi())) < 1e-8 * np.ptp(eq_lu.psi())

    # shared through the geometry cache
    again = GSstaticsolver.NKGSsolver(
        eq,
        solver_type="separable",
        boundary_greens=boundary_greens,
        reuse_geometry=True,
    )
    assert again.linear_GS_solver is solver.linear_GS_solver
    GSstaticsolver.clear_geometry_cache()
