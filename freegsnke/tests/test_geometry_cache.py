"""Tests for the opt-in geometry cache of NKGSsolver (reuse_geometry=True).

Solvers created with reuse_geometry=True on an identical grid share the
boundary Green's matrix and the factorised linear solver instead of rebuilding
them. Results must be bit-for-bit identical to solvers that build their own.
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
    GSstaticsolver.set_geometry_cache_size(1)
    yield
    GSstaticsolver.clear_geometry_cache()
    GSstaticsolver.set_geometry_cache_size(1)


def _equilibrium(tokamak, nx=65, ny=65):
    eq = equilibrium_update.Equilibrium(
        tokamak=tokamak, Rmin=0.1, Rmax=2.0, Zmin=-2.2, Zmax=2.2, nx=nx, ny=ny
    )
    profiles = ConstrainPaxisIp(eq, 8.1e3, 6.2e5, 0.5, alpha_m=1.8, alpha_n=1.2)
    eq.tokamak.set_coil_current("P6", 0)
    eq.tokamak["P6"].control = False
    eq.tokamak["Solenoid"].control = False
    eq.tokamak.set_coil_current("Solenoid", 15000)
    eq.tokamak.setControlCurrents(np.load(TEST_DATA_DIR / "test_controlCurrents.npy"))
    return eq, profiles


def _forward(tokamak, reuse):
    eq, profiles = _equilibrium(tokamak)
    solver = GSstaticsolver.NKGSsolver(eq, reuse_geometry=reuse)
    solver.forward_solve(eq, profiles, target_relative_tolerance=1e-8, suppress=True)
    return solver, eq.psi().copy(), solver.relative_change


def test_cached_solves_are_bit_identical(tokamak):
    _, psi_fresh, rel_fresh = _forward(tokamak, reuse=False)
    filler, psi_fill, rel_fill = _forward(tokamak, reuse=True)  # builds the cache
    user, psi_hit, rel_hit = _forward(tokamak, reuse=True)  # reuses it

    assert psi_fill.tobytes() == psi_fresh.tobytes()
    assert psi_hit.tobytes() == psi_fresh.tobytes()
    assert rel_fill == rel_fresh and rel_hit == rel_fresh

    assert user.greenfunc is filler.greenfunc
    assert user.linear_GS_solver is filler.linear_GS_solver
    assert not user.greenfunc.flags.writeable


def test_default_does_not_share(tokamak):
    a, _, _ = _forward(tokamak, reuse=False)
    b, _, _ = _forward(tokamak, reuse=False)
    assert a.greenfunc is not b.greenfunc
    assert a.greenfunc.flags.writeable


def test_different_grids_do_not_share_and_cache_is_bounded(tokamak):
    eq_a, _ = _equilibrium(tokamak, 65, 65)
    eq_b, _ = _equilibrium(tokamak, 33, 65)

    a = GSstaticsolver.NKGSsolver(eq_a, reuse_geometry=True)
    b = GSstaticsolver.NKGSsolver(eq_b, reuse_geometry=True)  # evicts grid A
    assert b.greenfunc.shape != a.greenfunc.shape
    assert len(GSstaticsolver._GEOMETRY_CACHE) == 1

    a2 = GSstaticsolver.NKGSsolver(eq_a, reuse_geometry=True)  # rebuilt
    assert a2.greenfunc is not a.greenfunc
    np.testing.assert_array_equal(a2.greenfunc, a.greenfunc)

    GSstaticsolver.set_geometry_cache_size(2)
    b2 = GSstaticsolver.NKGSsolver(eq_b, reuse_geometry=True)
    a3 = GSstaticsolver.NKGSsolver(eq_a, reuse_geometry=True)
    assert a3.greenfunc is a2.greenfunc
    assert len(GSstaticsolver._GEOMETRY_CACHE) == 2
    assert b2.greenfunc is not b.greenfunc  # b was evicted before the resize
