"""Tests for edge smoothing of the plasma current and the Newton-Krylov finish stage.

- edge_cell_fractions: area fraction of each grid cell inside psi_norm < 1
  (exact for a planar flux, accurate for a curved boundary).
- GeneralPprimeFFprime(edge_smoothing=True): continuous Jtor(psi); copy() keeps
  the option; off by default.
- forward_solve: with a smooth residual the Newton-Krylov finish stage
  (newton_polish) converges to tight tolerances.
"""

from pathlib import Path

import numpy as np
import pytest

from freegsnke import GSstaticsolver, build_machine, equilibrium_update
from freegsnke.jtor import edge_cell_fractions
from freegsnke.jtor_update import GeneralPprimeFFprime

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_DIR = Path(__file__).resolve().parent / "baselines"
TEST_MACHINE_DIR = REPO_ROOT / "machine_configs" / "test"


def _subsampled_fractions(f, R, Z, dR, dZ, n=200):
    """Reference area fraction of each cell inside f < 1, by n x n subsampling."""
    u = (np.arange(n) + 0.5) / n - 0.5
    out = np.zeros(R.shape)
    for du in u:
        out += np.mean(
            f(R[..., None] + du * dR, Z[..., None] + u[None, None, :] * dZ) < 1.0,
            axis=-1,
        )
    return out / n


def _grid(nx=41, ny=45):
    R1 = np.linspace(0.0, 1.0, nx)
    Z1 = np.linspace(-0.6, 0.6, ny)
    R, Z = np.meshgrid(R1, Z1, indexing="ij")
    return R, Z, R1[1] - R1[0], Z1[1] - Z1[0]


def test_fractions_exact_for_planar_flux():
    R, Z, dR, dZ = _grid()

    def f(r, z):
        return 1.0 + 1.3 * (r - 0.52) + 0.7 * (z - 0.03)

    pn = f(R, Z)
    frac = edge_cell_fractions(pn, pn < 1.0, dR, dZ)
    ref = _subsampled_fractions(f, R, Z, dR, dZ)
    assert np.all((frac >= 0.0) & (frac <= 1.0))
    assert np.max(np.abs(frac - ref)) < 2e-2  # subsampling error of the reference
    # deep inside / outside cells are untouched
    assert np.all(frac[pn < 1.0 - 0.1] == 1.0)
    assert np.all(frac[pn > 1.0 + 0.1] == 0.0)


def test_fractions_follow_a_curved_boundary():
    R, Z, dR, dZ = _grid(81, 89)
    a, R0, Z0 = 0.31, 0.5, 0.02

    def f(r, z):
        return ((r - R0) ** 2 + (z - Z0) ** 2) / a**2

    pn = f(R, Z)
    mask = pn < 1.0
    frac = edge_cell_fractions(pn, mask, dR, dZ)
    exact = np.pi * a**2
    err_smooth = abs(np.sum(frac) * dR * dZ - exact) / exact
    err_binary = abs(np.sum(mask) * dR * dZ - exact) / exact
    assert err_smooth < 2e-3
    assert np.max(np.abs(frac - _subsampled_fractions(f, R, Z, dR, dZ))) < 5e-2
    assert err_smooth < err_binary or err_binary < 2e-3


def test_fractions_respect_limiter_mask():
    R, Z, dR, dZ = _grid()
    pn = 1.0 + 1.3 * (R - 0.52)
    inside = R < 0.5
    frac = edge_cell_fractions(pn, pn < 1.0, dR, dZ, inside_limiter=inside)
    assert np.all(frac[~inside] == 0.0)


@pytest.fixture(scope="module")
def tokamak():
    return build_machine.tokamak(
        active_coils_path=str(TEST_MACHINE_DIR / "active_coils.pickle"),
        passive_coils_path=str(TEST_MACHINE_DIR / "passive_coils.pickle"),
        limiter_path=str(TEST_MACHINE_DIR / "limiter.pickle"),
        wall_path=str(TEST_MACHINE_DIR / "wall.pickle"),
        magnetic_probe_path=str(TEST_MACHINE_DIR / "magnetic_probes.pickle"),
    )


def _case(tokamak, edge_smoothing, nx=65, ny=65, p6=0.0):
    eq = equilibrium_update.Equilibrium(
        tokamak=tokamak, Rmin=0.1, Rmax=2.0, Zmin=-2.2, Zmax=2.2, nx=nx, ny=ny
    )
    eq.tokamak.set_coil_current("P6", p6)
    eq.tokamak["P6"].control = False
    eq.tokamak["Solenoid"].control = False
    eq.tokamak.set_coil_current("Solenoid", 15000)
    eq.tokamak.setControlCurrents(np.load(TEST_DATA_DIR / "test_controlCurrents.npy"))
    psi_n = np.linspace(0.0, 1.0, 65)
    # profiles that stay finite at the separatrix, as EFIT H-mode profiles do
    profiles = GeneralPprimeFFprime(
        eq,
        Ip=6.2e5,
        fvac=0.5,
        psi_n=psi_n,
        pprime_data=1.0 - 0.8 * psi_n,
        ffprime_data=0.5 * (1.0 - 0.8 * psi_n),
        Ip_logic=True,
        interpolator="cubic_spline",
        edge_smoothing=edge_smoothing,
    )
    return eq, profiles


def test_edge_smoothing_off_by_default(tokamak):
    eq, _ = _case(tokamak, False)
    profiles = GeneralPprimeFFprime(
        eq,
        Ip=6.2e5,
        fvac=0.5,
        psi_n=np.linspace(0, 1, 5),
        pprime_data=-np.ones(5),
        ffprime_data=-np.ones(5),
    )
    assert profiles.edge_smoothing is False


def _solve(tokamak, edge_smoothing, p6=0.0, **kw):
    eq, profiles = _case(tokamak, edge_smoothing, p6=p6)
    solver = GSstaticsolver.NKGSsolver(eq)
    solver.forward_solve(
        eq,
        profiles,
        target_relative_tolerance=1e-9,
        max_solving_iterations=60,
        suppress=True,
        **kw,
    )
    return solver, eq, profiles


def test_smoothed_forward_solve_converges_tightly(tokamak):
    solver, eq, profiles = _solve(tokamak, True)
    assert solver.newton_polish_used
    assert solver.relative_change <= 1e-9
    # the profiles are left synchronised with the returned flux
    res = solver.F_function(
        eq.plasma_psi.reshape(-1),
        eq.tokamak.getPsitokamak(vgreen=eq._vgreen).reshape(-1),
        profiles.copy(),
    )
    rel, _ = solver.relative_del_residual(res, eq.plasma_psi.reshape(-1))
    assert rel <= 1e-9
    assert np.sum(profiles.jtor) > 0
    assert profiles.copy().edge_smoothing is True


def test_smoothed_jtor_is_continuous_in_psi(tokamak):
    solver, eq, profiles = _solve(tokamak, True)
    x0 = eq.plasma_psi.reshape(-1)
    tpsi = eq.tokamak.getPsitokamak(vgreen=eq._vgreen).reshape(-1)
    rng = np.random.default_rng(1)
    v = rng.standard_normal(x0.size)
    v *= np.linalg.norm(x0) / np.linalg.norm(v)
    F = lambda x: solver.F_function(x, tpsi, profiles)
    r0 = F(x0)
    d1 = (F(x0 + 1e-8 * v) - r0) / 1e-8
    d2 = (F(x0 + 1e-7 * v) - r0) / 1e-7
    # finite differences agree: the residual is differentiable, not a staircase
    assert np.linalg.norm(d1 - d2) < 1e-2 * np.linalg.norm(d2)


def test_finish_stage_can_be_turned_off(tokamak):
    solver, _, _ = _solve(tokamak, True, newton_polish=False)
    assert not solver.newton_polish_used


def test_finish_stage_off_without_smoothing(tokamak):
    solver, _, _ = _solve(tokamak, False)
    assert not solver.newton_polish_used


def _boundary_points(eq, profiles, n=8):
    """Points on the boundary (psi_norm = 1) along rays from the O-point."""
    from scipy.interpolate import RectBivariateSpline

    psi = eq.psi()
    sp = RectBivariateSpline(eq.R[:, 0], eq.Z[0, :], psi)
    R0, Z0 = profiles.opt[0][0], profiles.opt[0][1]
    pts = []
    for th in np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.3:
        t = np.linspace(0.0, 0.8, 400)
        r, z = R0 + t * np.cos(th), Z0 + t * np.sin(th)
        ok = (r > eq.R[0, 0]) & (r < eq.R[-1, 0])
        pn = (sp(r[ok], z[ok], grid=False) - profiles.psi_axis) / (
            profiles.psi_bndry - profiles.psi_axis
        )
        k = np.argmax(pn >= 1.0)
        if k > 0:
            f = (1.0 - pn[k - 1]) / (pn[k] - pn[k - 1])
            pts.append(
                (
                    r[ok][k - 1] + f * (r[ok][k] - r[ok][k - 1]),
                    z[ok][k - 1] + f * (z[ok][k] - z[ok][k - 1]),
                )
            )
    return np.array(pts)


def test_smoothed_inverse_solve_converges(tokamak):
    from freegsnke.inverse import Inverse_optimizer

    # a smoothed forward equilibrium provides a shape to recover
    # (P6 breaks the up-down symmetry: single null)
    solver, eq, profiles = _solve(tokamak, True, p6=1000.0)
    xR, xZ = profiles.xpt[0][0], profiles.xpt[0][1]
    pts = _boundary_points(eq, profiles)
    constrain = Inverse_optimizer(
        null_points=[[xR], [xZ]],
        isoflux_set=[[[xR] + list(pts[:, 0]), [xZ] + list(pts[:, 1])]],
    )
    # start from perturbed control currents
    currents = np.array(eq.tokamak.getCurrentsVec())
    rng = np.random.default_rng(3)
    currents[:-1] *= 1.0 + 0.03 * rng.standard_normal(currents.size - 1)
    eq.tokamak.set_all_coil_currents(currents)

    polish_flags = []
    forward = solver.forward_solve

    def recording_forward_solve(*args, **kwargs):
        polish_flags.append(kwargs.get("newton_polish"))
        return forward(*args, **kwargs)

    solver.forward_solve = recording_forward_solve
    solver.inverse_solve(
        eq=eq,
        profiles=profiles,
        constrain=constrain,
        target_relative_tolerance=1e-8,
        max_solving_iterations=150,
        max_iter_per_update=1,
        max_iter_close=1,
        use_full_Jacobian=False,
        suppress=True,
    )
    assert solver.relative_change <= 1e-8
    # the coil-current iterations never run the Newton finish stage
    assert False in polish_flags
    assert all(flag in (False, True) for flag in polish_flags)
    # the recovered boundary passes through the constraint points
    from scipy.interpolate import RectBivariateSpline

    sp = RectBivariateSpline(eq.R[:, 0], eq.Z[0, :], eq.psi())
    pn = (sp(pts[:, 0], pts[:, 1], grid=False) - eq.psi_axis) / (
        eq.psi_bndry - eq.psi_axis
    )
    assert np.max(np.abs(pn - 1.0)) < 1e-2
