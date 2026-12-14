# SPDX-License-Identifier: MIT
"""Self-contained tests of ``hdsgpu`` (need a GPU and the built kernels). Every reference below is written from SPECIFICATION.md independently of the kernels:
a dense linear solve for the oxygen sweeps, an all-pairs NumPy evaluation of the mechanics, a NumPy product for the uptake sink."""
import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("no GPU", allow_module_level=True)

from hdsgpu import Spheroid, initial, oxygen, phenotype, population, rng
from hdsgpu import config as cfg
from hdsgpu.cellstate import APOPTOTIC, CYCLE_FIRST, CYCLE_SECOND, NECRO_LYSED, NECRO_SWELLING, QUIESCENT, Cells, Ch, reference_channels
from hdsgpu.cuda.bindings import ContactSolver, OxygenSolver, UptakeSink

DEV = torch.device("cuda")


# --- oxygen sweeps ---------------------------------------------------------------------------------------------------------------------------------
def dense_matrix(f: oxygen.LineFactors) -> np.ndarray:
    n = f.n
    T = np.zeros((n, n))
    for i in range(n):
        T[i, i] = 1.0 + 2.0 * f.a + f.b
        if i > 0:
            T[i, i - 1] = -f.a
        if i < n - 1:
            T[i, i + 1] = -f.a
    T[0, 0] = T[-1, -1] = 1.0 + f.a + f.b
    return T


def reference_step(u: np.ndarray, f: oxygen.LineFactors, mask: np.ndarray, value: float) -> np.ndarray:
    T = dense_matrix(f)
    u = np.where(mask, value, u)
    for axis in (2, 1, 0):
        moved = np.moveaxis(u, axis, 0)
        solved = np.linalg.solve(T, moved.reshape(f.n, -1)).reshape(moved.shape)
        u = np.where(mask, value, np.moveaxis(solved, 0, axis))
    return u


def random_field(n: int, seed: int = 3) -> np.ndarray:
    g = np.random.default_rng(seed)
    f = 38.0 * (0.3 + 0.7 * g.random((n, n, n)))
    f[: n // 4, : n // 4, : n // 4] *= 0.02
    return f


def test_oxygen_solver_matches_the_dense_solution():
    n, border = 24, 2
    f = oxygen.line_factors(n)
    mask = oxygen.border_mask(n, border)
    ref = random_field(n)
    dev = torch.tensor(ref, device=DEV).contiguous()
    solver = OxygenSolver(f, DEV, "fp64", border)
    for _ in range(5):
        ref = reference_step(ref, f, mask, cfg.BOUNDARY_VALUE)
        solver.step(dev)
    assert float(np.abs(ref - dev.cpu().numpy()).max()) < 1e-11


def test_oxygen_solver_fp32_tracks_fp64():
    n, border = 24, 2
    f = oxygen.line_factors(n)
    a = torch.tensor(random_field(n), device=DEV).contiguous()
    b = a.float().contiguous()
    s64, s32 = OxygenSolver(f, DEV, "fp64", border), OxygenSolver(f, DEV, "fp32", border)
    for _ in range(50):
        s64.step(a)
        s32.step(b)
    assert float((a - b.double()).abs().max()) < 1e-3


def test_oxygen_solver_conserves_mass_without_decay_and_border():
    n = 24
    f = oxygen.line_factors(n, decay=0.0)
    x = torch.tensor(random_field(n), device=DEV).contiguous()
    total = float(x.sum())
    OxygenSolver(f, DEV, "fp64", 0).step(x, repeats=20)
    assert abs(float(x.sum()) - total) < 1e-9 * total


def test_border_matches_the_specified_geometry():
    assert oxygen.border_layers() == 2
    mask = oxygen.border_mask(cfg.GRID, 2)
    assert int(mask.sum()) == cfg.GRID ** 3 - (cfg.GRID - 4) ** 3


# --- mechanics --------------------------------------------------------------------------------------------------------------------------------------
def brute_force_update(pos, radius, vprev):
    n = pos.shape[0]
    vel = np.zeros((n, 3))
    overlap = np.zeros(n)
    for i in range(n):
        d_vec = pos[i] - pos
        d = np.maximum(np.sqrt((d_vec ** 2).sum(1)), cfg.MIN_DISTANCE)
        R = radius[i] + radius
        S = cfg.ADHESION_RANGE * R
        rep = np.where(d <= R, (1.0 - d / R) ** 2, 0.0)
        adh = np.where(d < S, (1.0 - d / S) ** 2, 0.0)
        net = cfg.REPULSION * rep - cfg.ADHESION * cfg.ADHESION_AFFINITY * adh
        coef = np.where(np.abs(net) >= cfg.NEGLIGIBLE_FORCE, net / d, 0.0)
        coef[i] = 0.0
        rep[i] = 0.0
        vel[i] = (coef[:, None] * d_vec).sum(0)
        overlap[i] = rep.sum() / cfg.PRESSURE_NORM
    new = pos + 1.5 * cfg.DT_MECH * vel - 0.5 * cfg.DT_MECH * vprev
    return new, vel, overlap


def cluster(n, seed=5):
    g = np.random.default_rng(seed)
    pos = g.normal(scale=40.0, size=(n, 3))
    radius = 8.0 + 2.0 * g.random(n)
    vprev = g.normal(scale=0.1, size=(n, 3))
    return pos, radius, vprev


def test_contact_solver_matches_all_pairs():
    pos, radius, vprev = cluster(600)
    solver = ContactSolver("fp64")
    new, vel, pressure, voxel = solver.update(*(torch.tensor(a, device=DEV) for a in (pos, radius, vprev)))
    ref_new, ref_vel, ref_p = brute_force_update(pos, radius, vprev)
    scale = np.abs(ref_vel).max()
    assert np.abs(vel.cpu().numpy() - ref_vel).max() < 1e-11 * scale
    assert np.abs(pressure.cpu().numpy() - ref_p).max() < 1e-11 * ref_p.max()
    assert np.abs(new.cpu().numpy() - ref_new).max() < 1e-11
    ijk = np.clip(np.floor((new.cpu().numpy() - cfg.ORIGIN) / cfg.VOXEL_EDGE).astype(np.int64), 0, cfg.GRID - 1)
    assert (voxel.cpu().numpy() == (ijk[:, 2] * cfg.GRID + ijk[:, 1]) * cfg.GRID + ijk[:, 0]).all()


def test_contact_solver_fp32_tracks_fp64():
    pos, radius, vprev = cluster(600)
    args = [torch.tensor(a, device=DEV) for a in (pos, radius, vprev)]
    _, v64, p64, _ = ContactSolver("fp64").update(*args)
    _, v32, p32, _ = ContactSolver("fp32").update(*[a.float() for a in args])
    assert float((v64 - v32.double()).abs().max()) < 1e-4 * float(v64.abs().max())
    assert float((p64 - p32.double()).abs().max()) < 1e-4 * float(p64.max())


# --- uptake sink ------------------------------------------------------------------------------------------------------------------------------------
def test_sink_divides_each_voxel_by_the_product_of_its_cells_constants():
    g = np.random.default_rng(2)
    nvox = 1000
    voxel = g.integers(0, nvox, 3000)
    c = 1.0 + 0.05 * g.random(3000)
    rho = 38.0 * g.random(nvox)
    expected = rho.copy()
    for v, k in zip(voxel, c):
        expected[v] /= k
    dev_rho = torch.tensor(rho, device=DEV)
    sink = UptakeSink("fp64")
    sink.prepare(torch.tensor(voxel, device=DEV), torch.tensor(c, device=DEV))
    sink.apply(dev_rho)
    assert float(np.abs(dev_rho.cpu().numpy() - expected).max()) < 1e-12


# --- phenotype and population -----------------------------------------------------------------------------------------------------------------------
def make_cells(n, stage=QUIESCENT):
    pos = torch.zeros(n, 3, dtype=torch.float64, device=DEV)
    return Cells(torch.arange(n, device=DEV), pos, torch.zeros_like(pos), reference_channels(n, DEV), torch.full((n,), stage, dtype=torch.int64, device=DEV),
                 torch.zeros(n, dtype=torch.int64, device=DEV), torch.ones(n, dtype=torch.float64, device=DEV), torch.zeros(n, dtype=torch.bool, device=DEV),
                 torch.zeros(n, dtype=torch.float64, device=DEV))


def test_reference_cell_is_at_the_volume_fixed_point():
    c = make_cells(4)
    v0 = c.S[Ch.VOLUME].clone()
    phenotype.relax_volumes(c.S, cfg.DT_PHENO)
    assert float((c.S[Ch.VOLUME] - v0).abs().max()) < 1e-9


def test_proliferating_cell_doubles_then_divides_after_13_hours():
    c = make_cells(1)
    one = torch.ones(1, dtype=torch.float64, device=DEV)
    zero = torch.zeros(1, dtype=torch.float64, device=DEV)
    p = torch.full((1,), 38.0, dtype=torch.float64, device=DEV)
    divided_at = None
    for k in range(1, 400):
        # u_cycle = 0 forces the quiescent-to-cycling transition at the first update; the death deviates are 1 (never)
        divide, remove = phenotype.phenotype_update(c, p, cfg.DT_PHENO, one, one, zero)
        if bool(divide.any()):
            divided_at = k
            break
    assert divided_at is not None
    minutes = divided_at * cfg.DT_PHENO
    assert 13 * 60 - 12 <= minutes <= 13 * 60 + 12
    assert int(c.stage[0]) == CYCLE_SECOND
    assert float(c.S[Ch.VOLUME, 0]) > 1.6 * cfg.REFERENCE_VOLUME      # the volume has grown towards the doubled solid target before the division


def test_low_oxygen_causes_necrosis_with_certainty():
    c = make_cells(3)
    one = torch.ones(3, dtype=torch.float64, device=DEV)
    p = torch.tensor([1.0, 4.99, 38.0], dtype=torch.float64, device=DEV)
    phenotype.phenotype_update(c, p, cfg.DT_PHENO, one, one, one)
    assert c.stage.tolist() == [NECRO_SWELLING, NECRO_SWELLING, QUIESCENT]
    assert float(c.S[Ch.UPTAKE, 0]) == pytest.approx(0.1 * cfg.UPTAKE_RATE)
    assert float(c.S[Ch.UPTAKE, 2]) == cfg.UPTAKE_RATE
    assert float(c.S[Ch.RUPTURE, 0]) == pytest.approx(2.0 * float(c.S[Ch.VOLUME, 0]))
    assert float(c.S[Ch.TARGET_FLUID_FRAC, 0]) == 1.0                    # the necrotic cell swells


def test_apoptosis_is_removed_after_8_6_hours():
    c = make_cells(1)
    zero = torch.zeros(1, dtype=torch.float64, device=DEV)
    one = torch.ones(1, dtype=torch.float64, device=DEV)
    p = torch.full((1,), 38.0, dtype=torch.float64, device=DEV)
    phenotype.phenotype_update(c, p, cfg.DT_PHENO, zero, one, one)          # u_apoptosis = 0 < rate dt: apoptosis starts
    assert int(c.stage[0]) == APOPTOTIC
    steps = 1
    while True:
        steps += 1
        _, remove = phenotype.phenotype_update(c, p, cfg.DT_PHENO, one, one, one)
        if bool(remove.any()):
            break
        assert steps < 200
    assert abs(steps * cfg.DT_PHENO - 8.6 * 60) <= 12


def test_division_halves_volumes_and_places_daughter_and_parent():
    c = make_cells(3)
    c.pos[:] = torch.tensor([[0.0, 0, 0], [50, 0, 0], [100, 0, 0]], dtype=torch.float64, device=DEV)
    v = c.S[Ch.VOLUME].clone()
    r = c.S[Ch.RADIUS, 1].item()
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64, device=DEV)
    new = population.divide(c, torch.tensor([1], device=DEV), d, next_id=3)
    assert new.n == 4 and new.ids.tolist() == [0, 1, 2, 3]
    assert float(new.S[Ch.VOLUME, 1]) == pytest.approx(0.5 * float(v[1])) and float(new.S[Ch.VOLUME, 3]) == pytest.approx(0.5 * float(v[1]))
    assert new.pos[3].tolist() == pytest.approx([50.0, 0.0, r]) and new.pos[1].tolist() == pytest.approx([50.0, 0.0, -0.5 * r])
    assert bool(new.fresh[3]) and not bool(new.fresh[1])
    kept = population.remove(new, torch.tensor([0, 2], device=DEV))
    assert kept.ids.tolist() == [1, 3]


# --- lattice, random numbers, whole model -----------------------------------------------------------------------------------------------------------
def test_lattice_has_1157_cells_and_is_a_half_spheroid():
    pts = initial.half_spheroid()
    assert pts.shape == (1157, 3)
    assert pts[:, 0].max() <= 0.0 and np.sqrt((pts ** 2).sum(1)).max() < cfg.CUT_RADIUS


def test_random_deviates_are_uniform_and_depend_only_on_their_arguments():
    ids = torch.arange(200000, device=DEV)
    u = rng.deviates(1, 1, 1, ids)
    assert 0.0 <= float(u.min()) and float(u.max()) < 1.0
    assert abs(float(u.mean()) - 0.5) < 0.003 and abs(float(u.var()) - 1.0 / 12.0) < 0.002
    assert bool((rng.deviates(1, 1, 1, ids.flip(0)).flip(0) == u).all())
    assert not bool((rng.deviates(1, 2, 1, ids) == u).all())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_short_run_is_reproducible(precision):
    def run():
        m = Spheroid(precision, seed=7)
        m.advance(12.0)
        return m.observables(), m.field.clone()
    (o1, r1), (o2, r2) = run(), run()
    assert o1 == o2 and bool((r1 == r2).all())
    assert o1["cells"] == 1157 and 0.0 < o1["oxygen_min"] < cfg.BOUNDARY_VALUE
