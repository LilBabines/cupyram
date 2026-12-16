"""
Fork tests: what this fork changes on top of CuPyRAM 0.3.0

1. 'TL Line' is computed when compute_grids=False (0.3.0 left it at zero, and no test of the
   upstream suite runs with compute_grids=False).
2. c0 can be given per ray (array of length batch_size), not only as one scalar for all rays.
3. c_grid fixes the sound speed that sizes the grid shared by a batch (absorbing layer thickness,
   zmax, nz). With it, the result of a ray no longer depends on which other rays share its batch.
4. Stopping the calculation at a shorter rmax does not change the values before that range
   (property used to group rays by length).
5. zr_list gives the TL at several receiver depths from ONE propagation ('TL Lines'), with the
   formula of 'TL Line'. On depths that are grid points it equals the rows of 'TL Grid', without
   allocating the grid.

All environments are small (range-dependent sound speed, bathymetry and seabed), so the whole
file runs in a few seconds on a GPU.
"""

import numpy as np
import pytest
from cupyram import CuPyRAM

FREQ = 125.0
ZS = 6.0
ZR = 20.0
RMAX = 2000.0
DR = 50.0
LYRW = 20
C_GRID = 1500.0


def _env(kind):
    """Three different range-dependent environments (kind = 0, 1, 2)."""
    z_ss = np.array([0.0, 30.0, 60.0, 100.0])
    rp = np.array([200.0, 1000.0])
    cw = np.array([[1535.0, 1534.0],
                   [1512.0, 1513.0],
                   [1509.0, 1510.0],
                   [1510.0, 1511.0]])
    if kind == 0:      # flat, fast sandy bottom
        rbzb = np.array([[200.0, 80.0], [2000.0, 80.0]])
        cb, rhob, attn = 1700.0, 1.8, 0.5
    elif kind == 1:    # upslope
        rbzb = np.array([[200.0, 80.0], [1000.0, 60.0], [2000.0, 40.0]])
        cb, rhob, attn = 1650.0, 1.6, 0.8
    else:              # varying depth, slow muddy bottom
        rbzb = np.array([[200.0, 50.0], [800.0, 90.0], [2000.0, 70.0]])
        cb, rhob, attn = 1480.0, 1.18, 0.2
    return dict(z_ss=z_ss, rp_ss=rp, cw=cw, z_sb=np.array([0.0]), rp_sb=rp,
                cb=np.full((1, 2), cb), rhob=np.full((1, 2), rhob),
                attn=np.full((1, 2), attn), rbzb=rbzb)


def _run(kinds, rmax=RMAX, zr=ZR, **kwargs):
    """Run CuPyRAM on the listed environments. Returns (TL Line as [n_rays, n_ranges], model, result)."""
    envs = [_env(k) for k in kinds]
    lists = {key: [e[key].copy() for e in envs] for key in envs[0]}
    model = CuPyRAM(FREQ, ZS, zr,
                    lists['z_ss'], lists['rp_ss'], lists['cw'],
                    lists['z_sb'], lists['rp_sb'],
                    lists['cb'], lists['rhob'], lists['attn'], lists['rbzb'],
                    rmax=rmax, dr=DR, lyrw=LYRW, batch_size=len(kinds), **kwargs)
    result = model.run()
    return np.atleast_2d(np.asarray(result['TL Line'])), model, result


def test_tl_line_computed_without_grids():
    """compute_grids=False must give exactly the TL Line of compute_grids=True."""
    tl_grids, _, _ = _run([0, 1, 2], compute_grids=True)
    tl_nogrids, _, res = _run([0, 1, 2], compute_grids=False)

    assert not np.all(tl_nogrids == 0), "TL Line is all zeros with compute_grids=False"
    assert tl_nogrids.shape == tl_grids.shape
    assert np.array_equal(tl_nogrids, tl_grids), \
        f"TL Line differs with/without grids (max {np.abs(tl_nogrids - tl_grids).max():.3e} dB)"
    assert res['TL Grid'] is None

    print(f"✓ TL Line identical with and without grids ({tl_nogrids.shape[0]} rays x {tl_nogrids.shape[1]} ranges)")


def test_tl_line_without_grids_matches_pyram():
    """Each ray of a batch run without grids must match PyRAM run on that ray alone."""
    from pyram.PyRAM import PyRAM

    kinds = [0, 1, 2]
    tl, model, _ = _run(kinds, compute_grids=False)
    lam_batch = float(np.mean(model._c0_array)) / FREQ   # CuPyRAM sizes its grid with the batch-mean c0

    for i, k in enumerate(kinds):
        e = _env(k)
        pyram = PyRAM(FREQ, ZS, ZR, e['z_ss'], e['rp_ss'], e['cw'], e['z_sb'], e['rp_sb'],
                      e['cb'], e['rhob'], e['attn'], e['rbzb'],
                      rmax=RMAX, dr=DR, lyrw=LYRW, dz=0.1 * 1500 / FREQ)
        pyram._lambda = lam_batch
        ref = pyram.run()['TL Line']
        max_diff = np.max(np.abs(tl[i] - ref))
        others = [np.max(np.abs(tl[j] - ref)) for j in range(len(kinds)) if j != i]
        assert max_diff < 0.01, f"Ray {i} differs from PyRAM by {max_diff:.4f} dB (max allowed: 0.01 dB)"
        assert min(others) > 1.0, "Rays are not distinguishable: the test cannot detect a row mix-up"
        print(f"✓ Ray {i} vs PyRAM: max diff = {max_diff:.5f} dB (other rays differ by {min(others):.1f} dB or more)")


def test_per_ray_c0_matches_single_ray_runs():
    """A batch with one c0 per ray must equal the single-ray runs made with each scalar c0."""
    kinds = [0, 1, 2]
    c0 = np.array([1500.0, 1512.0, 1527.0])
    tl_batch, model, _ = _run(kinds, compute_grids=False, c0=c0, c_grid=C_GRID)
    assert np.array_equal(model._c0_array, c0)

    for i, k in enumerate(kinds):
        tl_single, _, _ = _run([k], compute_grids=False, c0=float(c0[i]), c_grid=C_GRID)
        assert np.array_equal(tl_batch[i], tl_single[0]), \
            f"Ray {i}: batch with per-ray c0 differs from single run (max {np.abs(tl_batch[i] - tl_single[0]).max():.3e} dB)"
    print("✓ Per-ray c0: batch equals the three single-ray runs, bit for bit")


def test_scalar_c0_still_applies_to_all_rays():
    """A scalar c0 keeps its meaning: the same value for every ray."""
    tl_scalar, model, _ = _run([0, 1, 2], compute_grids=False, c0=1600.0)
    tl_array, _, _ = _run([0, 1, 2], compute_grids=False, c0=np.full(3, 1600.0))
    assert np.array_equal(model._c0_array, np.full(3, 1600.0))
    assert np.array_equal(tl_scalar, tl_array)
    print("✓ Scalar c0 == array of identical c0")


def test_c_grid_makes_result_independent_of_batch():
    """With c_grid, a ray gives the same TL alone, in a batch, and at another position in a batch."""
    tl_alone, m_alone, _ = _run([1], compute_grids=False, c_grid=C_GRID)
    tl_batch, m_batch, _ = _run([0, 1, 2], compute_grids=False, c_grid=C_GRID)
    tl_other, m_other, _ = _run([2, 1], compute_grids=False, c_grid=C_GRID)

    assert m_alone.nz == m_batch.nz == m_other.nz, "c_grid should give the same depth grid in every batch"
    assert np.array_equal(tl_alone[0], tl_batch[1]), \
        f"Ray alone vs in batch: max {np.abs(tl_alone[0] - tl_batch[1]).max():.3e} dB"
    assert np.array_equal(tl_alone[0], tl_other[1]), \
        f"Ray alone vs other batch: max {np.abs(tl_alone[0] - tl_other[1]).max():.3e} dB"
    print(f"✓ With c_grid, ray result is bit-identical alone / in batch / at another position (nz = {m_alone.nz})")


def test_shorter_rmax_does_not_change_values():
    """Stopping at a shorter rmax must not change the values computed before it."""
    tl_long, _, res_long = _run([0, 1, 2], rmax=RMAX, compute_grids=False, c_grid=C_GRID)
    tl_short, _, res_short = _run([0, 1, 2], rmax=1200.0, compute_grids=False, c_grid=C_GRID)

    n = tl_short.shape[1]
    assert n < tl_long.shape[1]
    assert np.array_equal(np.asarray(res_short['Ranges']), np.asarray(res_long['Ranges'])[:n])
    assert np.array_equal(tl_short, tl_long[:, :n]), \
        f"Values change with rmax (max {np.abs(tl_short - tl_long[:, :n]).max():.3e} dB)"
    print(f"✓ rmax = 1200 m gives the first {n} values of rmax = {RMAX:.0f} m, bit for bit")


def test_tl_lines_at_several_receiver_depths():
    """zr_list: one run gives, for each depth, the TL line of a run made with zr = that depth."""
    kinds = [0, 1, 2]
    depths = [5.0, 20.0, 37.5]
    tl_line, _, res = _run(kinds, compute_grids=False, c_grid=C_GRID, zr_list=depths)
    lines = np.asarray(res['TL Lines'])

    assert lines.shape == (len(kinds), len(depths), tl_line.shape[1])
    assert np.array_equal(res['Receiver Depths'], depths)
    assert not np.all(lines == 0)

    for k, depth in enumerate(depths):
        tl_single, _, _ = _run(kinds, zr=depth, compute_grids=False, c_grid=C_GRID)
        max_diff = np.max(np.abs(lines[:, k, :] - tl_single))
        assert max_diff < 1e-9, f"Depth {depth} m: TL Lines differs from a run with zr={depth} by {max_diff:.3e} dB"
        if depth == ZR:
            assert np.max(np.abs(lines[:, k, :] - tl_line)) < 1e-9, "TL Lines at zr differs from TL Line"
    # The lines of different depths must be different, otherwise the test proves nothing
    assert np.max(np.abs(lines[:, 0, :] - lines[:, 1, :])) > 1.0
    print(f"✓ TL Lines: {len(depths)} depths from one run match {len(depths)} separate runs (< 1e-9 dB)")


def test_tl_lines_do_not_change_tl_line():
    """Asking for extra depths must not change 'TL Line'; without zr_list, 'TL Lines' is None."""
    tl_plain, _, res_plain = _run([0, 1, 2], compute_grids=False, c_grid=C_GRID)
    tl_multi, _, _ = _run([0, 1, 2], compute_grids=False, c_grid=C_GRID, zr_list=[5.0, 37.5])
    assert res_plain['TL Lines'] is None
    assert np.array_equal(tl_plain, tl_multi)
    print("✓ TL Line unchanged by zr_list")


def test_tl_lines_match_tl_grid_on_grid_depths():
    """On depths that are grid points, 'TL Lines' gives the rows of 'TL Grid'."""
    dz = 2.0
    depths = [10.0, 20.0, 40.0]
    _, _, res = _run([0, 1, 2], compute_grids=True, c_grid=C_GRID, dz=dz, zmplt=60.0, zr_list=depths)
    lines = np.asarray(res['TL Lines'])            # [rays, depths, ranges]
    grid = np.asarray(res['TL Grid'])              # [rays, grid depths, ranges]
    grid_depths = np.asarray(res['Depths'])

    for k, depth in enumerate(depths):
        row = int(np.argmin(np.abs(grid_depths - depth)))
        assert grid_depths[row] == depth, "the chosen depth is not a grid depth"
        max_diff = np.max(np.abs(lines[:, k, :] - grid[:, row, :]))
        assert max_diff < 1e-9, f"Depth {depth} m: TL Lines differs from TL Grid by {max_diff:.3e} dB"
    print(f"✓ TL Lines equals the TL Grid rows at {depths} m (< 1e-9 dB)")


def test_tl_lines_single_ray_shape_and_bounds():
    """Single ray: 'TL Lines' is [n_depths, n_ranges]. A depth outside the profile is refused."""
    _, _, res = _run([1], compute_grids=False, zr_list=[5.0, 20.0])
    assert np.asarray(res['TL Lines']).shape == (2, len(res['Ranges']))
    with pytest.raises(ValueError):
        _run([1], compute_grids=False, zr_list=[5.0, 500.0])
    print("✓ Single ray shape and depth check")
