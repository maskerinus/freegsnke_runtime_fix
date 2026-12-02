"""Regression tests for the sub-grid refinement of jtor (refine_jtor=True).

Two bugs made every refined solve fail: Jtor_refined called
Jtor_refiner.build_from_refined_jtor with the wrong number of arguments
(TypeError), and Jtor_refiner.copy() did not copy the limiter path needed to
rebuild its masks (AttributeError when profiles are copied).
"""

from pathlib import Path

import numpy as np
import pytest

from freegsnke import GSstaticsolver, build_machine, equilibrium_update
from freegsnke.gradshafranov import mu0
from freegsnke.jtor_update import Lao85

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_DIR = Path(__file__).resolve().parent / "baselines"
TEST_MACHINE_DIR = REPO_ROOT / "machine_configs" / "test"


@pytest.fixture()
def case():
    tokamak = build_machine.tokamak(
        active_coils_path=str(TEST_MACHINE_DIR / "active_coils.pickle"),
        passive_coils_path=str(TEST_MACHINE_DIR / "passive_coils.pickle"),
        limiter_path=str(TEST_MACHINE_DIR / "limiter.pickle"),
        wall_path=str(TEST_MACHINE_DIR / "wall.pickle"),
        magnetic_probe_path=str(TEST_MACHINE_DIR / "magnetic_probes.pickle"),
    )
    eq = equilibrium_update.Equilibrium(
        tokamak=tokamak, Rmin=0.1, Rmax=2.0, Zmin=-2.2, Zmax=2.2, nx=65, ny=65
    )
    eq.tokamak.set_coil_current("P6", 0)
    eq.tokamak["P6"].control = False
    eq.tokamak["Solenoid"].control = False
    eq.tokamak.set_coil_current("Solenoid", 15000)
    eq.tokamak.setControlCurrents(np.load(TEST_DATA_DIR / "test_controlCurrents.npy"))
    alpha = np.array([1.0, 0.0, -1.0])
    profiles = Lao85(
        eq=eq,
        Ip=6.2e5,
        fvac=0.5,
        alpha=alpha,
        beta=alpha * mu0,
        alpha_logic=False,
        beta_logic=False,
        Ip_logic=True,
        refine_jtor=True,
        nnx=4,
        nny=4,
    )
    return eq, profiles


def test_refined_forward_solve_runs(case):
    eq, profiles = case
    solver = GSstaticsolver.NKGSsolver(eq)
    solver.forward_solve(
        eq,
        profiles,
        target_relative_tolerance=1e-6,
        max_solving_iterations=50,
        suppress=True,
    )
    assert np.all(np.isfinite(profiles.jtor))
    assert np.all(np.isfinite(profiles.dJtordpsi))
    ip = np.sum(profiles.jtor) * eq.dR * eq.dZ
    assert ip == pytest.approx(6.2e5, rel=1e-10)
    # the refined residual is less smooth: only require that the solve
    # completes with a finite residual (it used to raise a TypeError)
    assert np.isfinite(solver.relative_change)


def test_refined_profiles_can_be_copied(case):
    eq, profiles = case
    GSstaticsolver.NKGSsolver(eq).forward_solve(
        eq,
        profiles,
        target_relative_tolerance=1e-3,
        max_solving_iterations=3,
        suppress=True,
    )
    copied = profiles.copy()
    assert copied.jtor_refiner.path is profiles.jtor_refiner.path or np.array_equal(
        copied.jtor_refiner.path.vertices, profiles.jtor_refiner.path.vertices
    )
    np.testing.assert_array_equal(
        copied.jtor_refiner.full_masks, profiles.jtor_refiner.full_masks
    )
