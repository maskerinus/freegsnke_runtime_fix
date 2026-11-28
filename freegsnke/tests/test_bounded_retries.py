"""Regression tests: step-resizing retry loops must be bounded.

When the Grad-Shafranov residual cannot be evaluated for any step size along a
proposed update (typically because the O-point leaves the limiter region), the
solvers used to shrink the step indefinitely inside a bare ``except:``. These
tests emulate that situation by wrapping ``F_function`` so that it raises for
every trial point except the last accepted one, and check that:

- the Newton-Krylov step is always finite (no 0/0 from null explored steps);
- ``forward_solve`` and ``inverse_solve`` return within a bounded number of
  residual evaluations, with a RuntimeWarning;
- KeyboardInterrupt is never swallowed.
"""

from pathlib import Path

import numpy as np
import pytest

from freegsnke import GSstaticsolver, build_machine, equilibrium_update
from freegsnke.inverse import Inverse_optimizer
from freegsnke.jtor_update import ConstrainPaxisIp
from freegsnke.nk_solver_H import nksolver

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_DIR = Path(__file__).resolve().parent / "baselines"
TEST_MACHINE_DIR = REPO_ROOT / "machine_configs" / "test"
MASTU_MACHINE_DIR = REPO_ROOT / "machine_configs" / "MAST-U"

NO_OPOINT = (
    "No O-point in the limiter region. Guess psi_plasma is likely inappropriate."
)


# ----------------------------------------------------------------------------
# Newton-Krylov solver (no machine needed)
# ----------------------------------------------------------------------------
def _linear_problem(n=50, seed=0):
    rng = np.random.default_rng(seed)
    x0 = 1.0 + rng.random(n)
    A = np.eye(n) + 0.1 * rng.random((n, n))
    return x0, A


def _run_arnoldi(F, x0, n_directions):
    R0 = F(x0)
    solver = nksolver(problem_dimension=len(x0))
    solver.Arnoldi_iteration(
        x0=x0.copy(),
        dx=R0.copy(),
        R0=R0,
        F_function=F,
        args=[],
        step_size=2.5,
        scaling_with_n=-1.0,
        target_relative_unexplained_residual=1e-6,
        max_n_directions=n_directions,
        clip=10,
    )
    return solver


def test_nk_step_finite_when_later_direction_loses_opoint():
    """Second explored direction fails for every step size.

    Previously the step was shrunk below the resolution of x0, the residual
    difference was exactly zero and the normalisation 0/0 made every entry of
    the Newton-Krylov step NaN, which no amount of later shrinking can fix.
    """
    x0, A = _linear_problem()
    state = {"moved_ok": 0, "calls": 0}

    def F(x):
        state["calls"] += 1
        if np.any(x != x0):
            if state["moved_ok"] >= 1:
                raise ValueError(NO_OPOINT)
            state["moved_ok"] += 1
        return A @ x - 1.0

    solver = _run_arnoldi(F, x0, n_directions=3)

    assert np.all(np.isfinite(solver.dx))
    assert len(solver.coeffs) == 1  # only the first direction is usable
    assert np.any(solver.dx)
    assert state["calls"] <= 2 + nksolver.max_step_shrinks + 1


def test_nk_null_step_when_first_direction_loses_opoint():
    """Every step away from x0 fails: the step is null and finite, and bounded."""
    x0, A = _linear_problem()
    state = {"calls": 0}

    def F(x):
        state["calls"] += 1
        if np.any(x != x0):
            raise ValueError(NO_OPOINT)
        return A @ x - 1.0

    solver = _run_arnoldi(F, x0, n_directions=3)

    assert np.all(np.isfinite(solver.dx))
    assert len(solver.coeffs) == 0
    assert not np.any(solver.dx)
    assert state["calls"] <= 1 + nksolver.max_step_shrinks + 1


def test_nk_does_not_swallow_keyboard_interrupt():
    x0, A = _linear_problem()

    def F(x):
        if np.any(x != x0):
            raise KeyboardInterrupt
        return A @ x - 1.0

    with pytest.raises(KeyboardInterrupt):
        _run_arnoldi(F, x0, n_directions=3)


# ----------------------------------------------------------------------------
# Static forward solve
# ----------------------------------------------------------------------------
@pytest.fixture()
def forward_case():
    tokamak = build_machine.tokamak(
        active_coils_path=str(TEST_MACHINE_DIR / "active_coils.pickle"),
        passive_coils_path=str(TEST_MACHINE_DIR / "passive_coils.pickle"),
        limiter_path=str(TEST_MACHINE_DIR / "limiter.pickle"),
        wall_path=str(TEST_MACHINE_DIR / "wall.pickle"),
        magnetic_probe_path=str(TEST_MACHINE_DIR / "magnetic_probes.pickle"),
    )
    eq = equilibrium_update.Equilibrium(
        tokamak=tokamak, Rmin=0.1, Rmax=2.0, Zmin=-2.2, Zmax=2.2, nx=65, ny=129
    )
    profiles = ConstrainPaxisIp(eq, 8.1e3, 6.2e5, 0.5, alpha_m=1.8, alpha_n=1.2)
    eq.tokamak.set_coil_current("P6", 0)
    eq.tokamak["P6"].control = False
    eq.tokamak["Solenoid"].control = False
    eq.tokamak.set_coil_current("Solenoid", 15000)
    eq.tokamak.setControlCurrents(np.load(TEST_DATA_DIR / "test_controlCurrents.npy"))
    return eq, profiles


def _opoint_lost_for_any_step(solver, exc=ValueError):
    """Wrap solver.F_function: after the first successful evaluation, raise for
    every plasma_psi except the last one accepted (the one that last evaluated)."""
    original = solver.F_function
    state = {"accepted": None, "calls": 0}

    def wrapped(plasma_psi, tokamak_psi, profiles):
        state["calls"] += 1
        if state["accepted"] is not None and not np.array_equal(
            plasma_psi, state["accepted"]
        ):
            raise exc(NO_OPOINT) if exc is ValueError else exc()
        res = original(plasma_psi, tokamak_psi, profiles)
        state["accepted"] = np.copy(plasma_psi)
        return res

    solver.F_function = wrapped
    return state


def test_forward_solve_stops_when_no_step_keeps_opoint(forward_case):
    eq, profiles = forward_case
    solver = GSstaticsolver.NKGSsolver(eq)
    state = _opoint_lost_for_any_step(solver)

    with pytest.warns(RuntimeWarning, match="stopped early"):
        solver.forward_solve(
            eq,
            profiles,
            target_relative_tolerance=1e-8,
            max_solving_iterations=40,
            Picard_handover=0.0,  # Picard updates: the update itself is non-null
            suppress=True,
        )

    assert solver.step_exhausted
    # 1 initial evaluation + (max_step_shrinks + 1) attempts on the first update
    assert state["calls"] <= 1 + solver.max_step_shrinks + 1
    assert np.all(np.isfinite(eq.plasma_psi))
    np.testing.assert_array_equal(eq.plasma_psi.reshape(-1), state["accepted"])
    assert solver.relative_change > 1e-8


def test_forward_solve_newton_krylov_is_bounded(forward_case):
    """With NK steps, exploration of lost-O-point directions must not hang either."""
    eq, profiles = forward_case
    solver = GSstaticsolver.NKGSsolver(eq)
    state = _opoint_lost_for_any_step(solver)
    max_iter = 5

    # null Krylov steps are accepted and new random directions explored, so the
    # solve ends at the iteration limit rather than by step exhaustion
    solver.forward_solve(
        eq,
        profiles,
        target_relative_tolerance=1e-8,
        max_solving_iterations=max_iter,
        Picard_handover=1e10,  # Newton-Krylov from the first iteration
        suppress=True,
    )

    per_iteration = 2 * (solver.max_step_shrinks + 1) + 1
    assert state["calls"] <= 1 + max_iter * per_iteration
    assert np.all(np.isfinite(eq.plasma_psi))


def test_forward_solve_does_not_swallow_keyboard_interrupt(forward_case):
    eq, profiles = forward_case
    solver = GSstaticsolver.NKGSsolver(eq)
    _opoint_lost_for_any_step(solver, exc=KeyboardInterrupt)

    with pytest.raises(KeyboardInterrupt):
        solver.forward_solve(
            eq,
            profiles,
            1e-8,
            max_solving_iterations=5,
            Picard_handover=0.0,
            suppress=True,
        )


# ----------------------------------------------------------------------------
# Static inverse solve: control-current resizing loop
# ----------------------------------------------------------------------------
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

    # start from a diverted equilibrium, so that inverse_solve checks that
    # control-current updates preserve the X-point (check_core_mask)
    currents = np.array(eq.tokamak.getCurrentsVec())
    currents[:12] = np.load(TEST_DATA_DIR / "test_inverse_control_currents.npy")
    eq.tokamak.set_all_coil_currents(currents)
    GSstaticsolver.NKGSsolver(eq).forward_solve(eq, profiles, 1e-6, suppress=True)
    assert profiles.diverted_core_mask is not None
    return eq, profiles, constrain


def _wrap_resize_calls(solver, mode):
    """inverse_solve calls F_function by keyword: the first such call is the
    initial residual, the following ones are the control-current resize checks.

    mode="raise": the O-point is lost for every resized update.
    mode="no_xpoint": F succeeds but no X-point survives (limited target).
    """
    original = solver.F_function
    state = {"kw_calls": 0}

    def wrapped(*args, **kwargs):
        if kwargs:
            state["kw_calls"] += 1
            if state["kw_calls"] > 1:
                if mode == "raise":
                    raise ValueError(NO_OPOINT)
                res = original(*args, **kwargs)
                kwargs["profiles"].xpt = np.zeros((0, 3))
                return res
        return original(*args, **kwargs)

    solver.F_function = wrapped
    return state


@pytest.mark.parametrize(
    "mode,match",
    [("raise", "keeps an O-point"), ("no_xpoint", "keeps an X-point")],
)
def test_inverse_resize_loop_is_bounded(inverse_case, mode, match):
    eq, profiles, constrain = inverse_case
    solver = GSstaticsolver.NKGSsolver(eq)
    state = _wrap_resize_calls(solver, mode)
    n_iterations = 2
    currents_before = np.copy(eq.tokamak.getCurrentsVec())

    with pytest.warns(RuntimeWarning, match=match):
        solver.inverse_solve(
            eq=eq,
            profiles=profiles,
            constrain=constrain,
            target_relative_tolerance=1e-6,
            max_solving_iterations=n_iterations,
            use_full_Jacobian=False,
            suppress=True,
        )

    assert state["kw_calls"] <= 1 + n_iterations * solver.max_step_shrinks
    currents_after = np.asarray(eq.tokamak.getCurrentsVec())
    if mode == "raise":
        # every update was rejected: the coil currents are unchanged
        np.testing.assert_array_equal(currents_after, currents_before)
    else:
        # limited target: the largest O-point-preserving update is applied
        assert not np.allclose(currents_after, currents_before)
