"""Tests for inverse_solve options added for vertically unstable plasmas."""

from pathlib import Path

import numpy as np
import pytest

from freegsnke import GSstaticsolver, build_machine, equilibrium_update
from freegsnke.inverse import Inverse_optimizer
from freegsnke.jtor_update import ConstrainPaxisIp

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_DIR = Path(__file__).resolve().parent / "baselines"
MASTU_MACHINE_DIR = REPO_ROOT / "machine_configs" / "MAST-U"


@pytest.fixture()
def inverse_case():
    tokamak = build_machine.tokamak(
        active_coils_path=str(MASTU_MACHINE_DIR / "MAST-U_like_active_coils.pickle"),
        passive_coils_path=str(MASTU_MACHINE_DIR / "MAST-U_like_passive_coils.pickle"),
        limiter_path=str(MASTU_MACHINE_DIR / "MAST-U_like_limiter.pickle"),
        wall_path=str(MASTU_MACHINE_DIR / "MAST-U_like_wall.pickle"),
    )
    eq = equilibrium_update.Equilibrium(
        tokamak=tokamak, Rmin=0.1, Rmax=2.0, Zmin=-2.2, Zmax=2.2, nx=65, ny=129
    )
    profiles = ConstrainPaxisIp(
        eq=eq, paxis=8e3, Ip=6e5, fvac=0.5, alpha_m=1.8, alpha_n=1.2
    )
    rx, zx, rout, rin = 0.6, 1.1, 1.4, 0.34
    constrain = Inverse_optimizer(
        null_points=[[rx, rx], [zx, -zx]],
        isoflux_set=np.array(
            [
                [
                    [rx, rx, rin, rout, 1.0, 1.0, 0.8, 0.8],
                    [zx, -zx, 0.0, 0.0, 2.0, -2.0, 1.62, -1.62],
                ]
            ]
        ),
    )
    eq.tokamak.set_coil_current("Solenoid", 5000)
    eq.tokamak["Solenoid"].control = False
    currents = np.array(eq.tokamak.getCurrentsVec())
    currents[:12] = np.load(TEST_DATA_DIR / "test_inverse_control_currents.npy")
    eq.tokamak.set_all_coil_currents(currents)
    return eq, profiles, constrain


@pytest.mark.parametrize("max_iter_close", [1, 50])
def test_max_iter_close_limits_forward_iterations(inverse_case, max_iter_close):
    eq, profiles, constrain = inverse_case
    solver = GSstaticsolver.NKGSsolver(eq)
    requested = []
    forward = solver.forward_solve

    def recording_forward_solve(*args, **kwargs):
        requested.append(kwargs.get("max_solving_iterations"))
        return forward(*args, **kwargs)

    solver.forward_solve = recording_forward_solve
    solver.inverse_solve(
        eq=eq,
        profiles=profiles,
        constrain=constrain,
        target_relative_tolerance=1e-4,
        max_solving_iterations=40,
        max_iter_per_update=1,
        max_iter_close=max_iter_close,
        use_full_Jacobian=False,
        suppress=True,
    )
    assert requested, "inverse_solve made no forward solves"
    if max_iter_close == 50:
        # the default: the close-to-convergence phase is reached and uses 50
        assert max(requested) == 50
    else:
        assert max(requested) == 1
