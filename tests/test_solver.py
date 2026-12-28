import pytest
import numpy as np
from app.physics.baseline import DEFAULT_BASELINE
from app.physics.geometry import DEFAULT_GEOMETRY, BoundarySide
from app.physics.solver import Solver, HeatSourceBuilder


def test_default_geometry_dimensions():
    assert DEFAULT_GEOMETRY is not None
    assert DEFAULT_GEOMETRY.length_x == 120
    assert DEFAULT_GEOMETRY.length_y == 80
    assert DEFAULT_GEOMETRY.total_cooling_length == 280
    assert DEFAULT_GEOMETRY.cell_at(80, 25) == DEFAULT_GEOMETRY.cells[1]
    assert DEFAULT_GEOMETRY.cell_at(1, 25) is None

    for cell in DEFAULT_GEOMETRY.cells:
        assert cell.width == 34
        assert cell.height == 22
        assert cell.area == 748
    for zone in DEFAULT_GEOMETRY.cooling_zones:
        if (zone.side == BoundarySide.TOP) or (zone.side == BoundarySide.BOTTOM):
            assert zone.length == 80
        if (zone.side == BoundarySide.LEFT) or (zone.side == BoundarySide.RIGHT):
            assert zone.length == 60


def test_lattice_coordinates():
    solver = Solver(spacing_mm=1.0)
    assert solver.nx == 121
    assert solver.ny == 81
    assert solver.lattice_x[0] == 0
    assert solver.lattice_x[-1] == 120
    assert solver.lattice_y[0] == 0
    assert solver.lattice_y[-1] == 80
    assert (solver.lattice_y[1] - solver.lattice_y[0]) == solver.spacing_mm
    assert (solver.lattice_x[1] - solver.lattice_x[0]) == solver.spacing_mm


@pytest.mark.parametrize("spacing", [1.0, 0.5, 0.25])
def test_cell_weights_are_in_unit_interval(spacing):
    solver = Solver(spacing_mm=spacing)
    heat_source = HeatSourceBuilder(
        DEFAULT_GEOMETRY,
        solver.lattice_x,
        solver.lattice_y,
    )
    for weights in heat_source.cell_weights.values():
        assert weights.shape == (solver.ny, solver.nx)
        assert np.all((weights >= 0.0) & (weights <= 1.0))


@pytest.mark.parametrize("spacing", [1.0, 0.5, 0.25])
def test_cell_weights_sum_to_geometric_area(spacing):
    solver = Solver(spacing_mm=spacing)
    heat_source = HeatSourceBuilder(
        DEFAULT_GEOMETRY,
        solver.lattice_x,
        solver.lattice_y,
    )
    for cell in DEFAULT_GEOMETRY.cells:
        weights = heat_source.cell_weights[cell.cell_id]
        assert weights.sum() * (solver.spacing_mm**2) == pytest.approx(cell.area)

    total_area = sum(
        weights.sum() for weights in heat_source.cell_weights.values()
    ) * (solver.spacing_mm**2)
    expected_area = sum(cell.area for cell in DEFAULT_GEOMETRY.cells)
    assert total_area == pytest.approx(expected_area)


@pytest.mark.parametrize("spacing", [1.0, 0.5, 0.25])
def test_cell_weights_fractional_boundary_nodes(spacing):
    solver = Solver(spacing_mm=spacing)
    heat_source = HeatSourceBuilder(
        DEFAULT_GEOMETRY,
        solver.lattice_x,
        solver.lattice_y,
    )
    cell = DEFAULT_GEOMETRY.cell(1)
    weights = heat_source.cell_weights[cell.cell_id]

    ix_min = int(round(cell.x_min / spacing))
    ix_max = int(round(cell.x_max / spacing))
    iy_min = int(round(cell.y_min / spacing))
    iy_max = int(round(cell.y_max / spacing))
    ix_mid = (ix_min + ix_max) // 2
    iy_mid = (iy_min + iy_max) // 2

    # Interior node: control volume lies entirely inside the cell
    assert weights[iy_mid, ix_mid] == pytest.approx(1.0)

    # Edge nodes: half of the control volume is inside the cell
    assert weights[iy_mid, ix_min] == pytest.approx(0.5)
    assert weights[iy_mid, ix_max] == pytest.approx(0.5)
    assert weights[iy_min, ix_mid] == pytest.approx(0.5)
    assert weights[iy_max, ix_mid] == pytest.approx(0.5)

    # Corner nodes: one quarter of the control volume is inside the cell
    assert weights[iy_min, ix_min] == pytest.approx(0.25)
    assert weights[iy_min, ix_max] == pytest.approx(0.25)
    assert weights[iy_max, ix_min] == pytest.approx(0.25)
    assert weights[iy_max, ix_max] == pytest.approx(0.25)

    # Nodes whose control volume is completely outside the cell
    assert weights[iy_mid, ix_min - 1] == pytest.approx(0.0)
    assert weights[iy_mid, ix_max + 1] == pytest.approx(0.0)
    assert weights[iy_min - 1, ix_mid] == pytest.approx(0.0)
    assert weights[iy_max + 1, ix_mid] == pytest.approx(0.0)


@pytest.mark.parametrize("cell_id", [1, 2, 3, 4])
@pytest.mark.parametrize("spacing", [1.0, 0.5])
def test_heat_gen_mult_only_affects_that_cell(cell_id, spacing):
    solver = Solver(spacing_mm=spacing, current_I=27.0)
    heat_source = HeatSourceBuilder(
        DEFAULT_GEOMETRY,
        solver.lattice_x,
        solver.lattice_y,
    )
    base_mult = [1.0, 1.0, 1.0, 1.0]
    bumped_mult = base_mult.copy()
    bumped_mult[cell_id - 1] = 2.0

    q_base = heat_source.build(DEFAULT_BASELINE, base_mult, solver.current_I)
    q_bumped = heat_source.build(DEFAULT_BASELINE, bumped_mult, solver.current_I)

    weights = heat_source.cell_weights[cell_id]
    inside = weights > 0.0

    # Every node covered by this cell (interior and fractional boundary
    # nodes) must increase exactly in proportion to the multiplier change
    ratio_sq = (solver.current_I / DEFAULT_BASELINE.ref_current) ** 2
    expected_delta = (
        DEFAULT_BASELINE.cell_heat_generation[cell_id - 1]
        * (bumped_mult[cell_id - 1] - base_mult[cell_id - 1])
        * ratio_sq
        * weights
    )
    np.testing.assert_allclose(
        q_bumped - q_base,
        expected_delta,
        rtol=1e-12,
        atol=1e-12,
    )

    # Nodes outside this cell (background and all other cells) are unchanged
    np.testing.assert_allclose(
        q_bumped[~inside],
        q_base[~inside],
        rtol=0.0,
        atol=1e-12,
    )

    # Other cells' interior values are unchanged too
    for other_id in heat_source.cell_weights:
        if other_id == cell_id:
            continue
        other_weights = heat_source.cell_weights[other_id]
        other_inside = other_weights > 0.0
        np.testing.assert_allclose(
            q_bumped[other_inside],
            q_base[other_inside],
            rtol=0.0,
            atol=1e-12,
        )

@pytest.mark.parametrize("spacing", [1.0, 0.5, 0.25])
def test_heat_source_scaling_and_values(spacing):
    solver = Solver(spacing_mm=spacing)
    heat_source = HeatSourceBuilder(
        DEFAULT_GEOMETRY,
        solver.lattice_x,
        solver.lattice_y,
    )
    cell = DEFAULT_GEOMETRY.cell(1)
    ix_min = int(round(cell.x_min / spacing))
    ix_max = int(round(cell.x_max / spacing))
    iy_min = int(round(cell.y_min / spacing))
    iy_max = int(round(cell.y_max / spacing))
    ix_mid = (ix_min + ix_max) // 2
    iy_mid = (iy_min + iy_max) // 2
    
    q = heat_source.build(
        DEFAULT_BASELINE,
        solver.heat_gen_mult,
        solver.current_I
    )
    
    ref_value = (heat_source.cell_weights[cell.cell_id][iy_mid, ix_mid] 
                * DEFAULT_BASELINE.cell_heat_generation[cell.cell_id-1] 
                * solver.heat_gen_mult[cell.cell_id-1]
                * (solver.current_I / DEFAULT_BASELINE.ref_current)**2)
    
    assert q[iy_mid, ix_mid] == ref_value 
    
    # double I
    q2 = heat_source.build(
            DEFAULT_BASELINE,
            solver.heat_gen_mult,
            2*solver.current_I
        )
    assert np.allclose(q2, 4*q)


@pytest.mark.parametrize("spacing", [1.0, 0.5])
def test_heat_source_total_power_matches_geometric(spacing):
    heat_gen_mult = (1.0, 2.0, 1.05, 0.8)
    current_I = 27.0
    solver = Solver(
        spacing_mm=spacing,
        heat_gen_mult=heat_gen_mult,
        current_I=current_I,
    )
    heat_source = HeatSourceBuilder(
        DEFAULT_GEOMETRY,
        solver.lattice_x,
        solver.lattice_y,
    )
    q = heat_source.build(DEFAULT_BASELINE, heat_gen_mult, current_I)

    # Sum of q over grid nodes times node area gives W per metre depth
    generated = q.sum() * (solver.spacing_mm * 1e-3) ** 2
    ratio_sq = (current_I / DEFAULT_BASELINE.ref_current) ** 2
    geometric = sum(
        q0 * m * cell.area * 1e-6
        for q0, m, cell in zip(
            DEFAULT_BASELINE.cell_heat_generation,
            heat_gen_mult,
            DEFAULT_GEOMETRY.cells,
        )
    ) * ratio_sq

    assert generated == pytest.approx(geometric, rel=1e-12)


@pytest.mark.parametrize("spacing", [1.0, 0.5])
def test_heat_source_boundary_nodes_scaled_by_weight(spacing):
    solver = Solver(spacing_mm=spacing, current_I=27.0)
    heat_source = HeatSourceBuilder(
        DEFAULT_GEOMETRY,
        solver.lattice_x,
        solver.lattice_y,
    )
    cell = DEFAULT_GEOMETRY.cell(1)
    weights = heat_source.cell_weights[cell.cell_id]
    heat_gen_mult = (1.0, 1.0, 1.0, 1.0)
    q = heat_source.build(DEFAULT_BASELINE, heat_gen_mult, solver.current_I)

    ratio_sq = (solver.current_I / DEFAULT_BASELINE.ref_current) ** 2
    full_q = (
        DEFAULT_BASELINE.cell_heat_generation[cell.cell_id - 1]
        * heat_gen_mult[cell.cell_id - 1]
        * ratio_sq
    )

    ix_min = int(round(cell.x_min / spacing))
    ix_max = int(round(cell.x_max / spacing))
    iy_min = int(round(cell.y_min / spacing))
    iy_max = int(round(cell.y_max / spacing))
    ix_mid = (ix_min + ix_max) // 2
    iy_mid = (iy_min + iy_max) // 2

    assert q[iy_mid, ix_mid] == pytest.approx(full_q)
    assert q[iy_mid, ix_min] == pytest.approx(0.5 * full_q)
    assert q[iy_min, ix_mid] == pytest.approx(0.5 * full_q)
    assert q[iy_min, ix_min] == pytest.approx(0.25 * full_q)
    assert weights[iy_min, ix_min] == pytest.approx(0.25)


@pytest.mark.parametrize("spacing", [1.0, 0.5, 8.0])
def test_cooling_factor_effective_zone_lengths(spacing):
    solver = Solver(
        spacing_mm=spacing,
        cooling_mult=(1.0, 1.0, 1.0, 1.0),
    )
    for zone in DEFAULT_GEOMETRY.cooling_zones:
        id_xy = 0 if zone.side in (BoundarySide.BOTTOM, BoundarySide.TOP) else 1
        axis = solver.lattice_x if id_xy == 0 else solver.lattice_y
        h = axis[1] - axis[0]
        hc = solver._cooling_factor(zone.side, id_xy)
        scale = (
            solver.cooling_mult[zone.zone_id - 1]
            * DEFAULT_BASELINE.cooling_coefficient[zone.zone_id - 1]
        )
        effective_length_mm = hc.sum() / scale * h
        assert effective_length_mm == pytest.approx(zone.length, rel=1e-12)


def test_cooling_factor_endpoint_fractions():
    solver = Solver(spacing_mm=1.0, cooling_mult=(1.0, 1.0, 1.0, 1.0))
    for zone in DEFAULT_GEOMETRY.cooling_zones:
        id_xy = 0 if zone.side in (BoundarySide.BOTTOM, BoundarySide.TOP) else 1
        axis = solver.lattice_x if id_xy == 0 else solver.lattice_y
        h = axis[1] - axis[0]
        hc = solver._cooling_factor(zone.side, id_xy)
        scale = (
            solver.cooling_mult[zone.zone_id - 1]
            * DEFAULT_BASELINE.cooling_coefficient[zone.zone_id - 1]
        )
        frac = hc / scale
        lo, hi = zone.start[id_xy], zone.end[id_xy]
        i_lo = int(round(lo / h))
        i_hi = int(round(hi / h))
        i_mid = (i_lo + i_hi) // 2

        assert frac[i_lo] == pytest.approx(0.5)
        assert frac[i_hi] == pytest.approx(0.5)
        assert frac[i_mid] == pytest.approx(1.0)
        assert frac[i_lo - 1] == pytest.approx(0.0)
        assert frac[i_hi + 1] == pytest.approx(0.0)


def test_cooling_mult_scales_only_its_zone():
    base = Solver(spacing_mm=1.0, cooling_mult=(1.0, 1.0, 1.0, 1.0))
    bumped = Solver(spacing_mm=1.0, cooling_mult=(0.5, 1.0, 1.0, 1.0))
    sides = (
        (BoundarySide.BOTTOM, 0),
        (BoundarySide.RIGHT, 1),
        (BoundarySide.TOP, 0),
        (BoundarySide.LEFT, 1),
    )
    for side, id_xy in sides:
        base_hc = base._cooling_factor(side, id_xy)
        bumped_hc = bumped._cooling_factor(side, id_xy)
        if side == BoundarySide.BOTTOM:
            np.testing.assert_allclose(bumped_hc, 0.5 * base_hc, rtol=0.0, atol=1e-12)
        else:
            np.testing.assert_allclose(bumped_hc, base_hc, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("spacing", [1.0, 0.5])
def test_energy_balance_healthy(spacing):
    solver = Solver(
        spacing_mm=spacing,
        heat_gen_mult=(1.0, 1.0, 1.0, 1.0),
        cooling_mult=(1.0, 1.0, 1.0, 1.0),
        current_I=27.0,
    )
    diag = solver.energy_balance()
    assert diag["generated_W_per_m"] == pytest.approx(109.0584, rel=1e-12)
    assert diag["geometric_W_per_m"] == pytest.approx(109.0584, rel=1e-12)
    assert diag["removed_W_per_m"] == pytest.approx(diag["generated_W_per_m"], rel=1e-9)
    assert diag["relative_error"] < 1e-9


def test_energy_balance_faulty_case():
    solver = Solver(
        spacing_mm=1.0,
        heat_gen_mult=(1.0, 2.0, 1.0, 1.0),
        cooling_mult=(0.5, 1.0, 1.0, 1.0),
        current_I=27.0,
    )
    diag = solver.energy_balance()
    assert diag["generated_W_per_m"] == pytest.approx(
        diag["geometric_W_per_m"], rel=1e-12
    )
    assert diag["removed_W_per_m"] == pytest.approx(
        diag["generated_W_per_m"], rel=1e-9
    )
    assert diag["relative_error"] < 1e-9


def test_energy_balance_no_arg_matches_passed_T():
    solver = Solver(
        spacing_mm=2.0,
        heat_gen_mult=(1.0, 1.0, 1.0, 1.0),
        cooling_mult=(1.0, 1.0, 1.0, 1.0),
    )
    T = solver.pde_solver()
    assert solver.energy_balance(T) == pytest.approx(solver.energy_balance())


def test_energy_balance_invalid_shape():
    solver = Solver(spacing_mm=1.0)
    with pytest.raises(ValueError):
        solver.energy_balance(np.zeros((2, 2)))


@pytest.fixture(scope="module")
def healthy_1mm():
    solver = Solver(
        spacing_mm=1.0,
        heat_gen_mult=(1.0, 1.0, 1.0, 1.0),
        cooling_mult=(1.0, 1.0, 1.0, 1.0),
        current_I=27.0,
    )
    return solver, solver.pde_solver()


def test_healthy_field_sanity_and_symmetry(healthy_1mm):
    solver, T = healthy_1mm
    T_cool = solver.baseline.coolant_temperature

    assert np.isfinite(T).all()
    assert T.min() > T_cool
    assert T.max() > T.min()
    assert T.min() == pytest.approx(34.02612, abs=5e-3)
    assert T.max() == pytest.approx(41.01751, abs=5e-3)
    assert T.mean() == pytest.approx(37.37075, abs=5e-3)

    assert np.max(np.abs(T - T[:, ::-1])) < 1e-8  # left-right symmetry
    assert np.max(np.abs(T - T[::-1, :])) < 1e-8  # top-bottom symmetry


def test_mesh_convergence_fast():
    def solve(spacing):
        return Solver(
            spacing_mm=spacing,
            heat_gen_mult=(1.0, 1.0, 1.0, 1.0),
            cooling_mult=(1.0, 1.0, 1.0, 1.0),
            current_I=27.0,
        ).pde_solver()

    T_2 = solve(2.0)
    T_1 = solve(1.0)
    T_05 = solve(0.5)

    d_coarse = T_2 - T_1[::2, ::2]
    d_fine = T_1 - T_05[::2, ::2]

    # Finer grid difference should be smaller than coarser grid difference
    assert np.max(np.abs(d_fine)) < np.max(np.abs(d_coarse))
    assert np.sqrt(np.mean(d_fine**2)) < np.sqrt(np.mean(d_coarse**2))
    assert np.linalg.norm(d_fine) / np.linalg.norm(T_1) < (
        np.linalg.norm(d_coarse) / np.linalg.norm(T_2)
    )


def test_mesh_convergence_second_order():
    def solve(spacing):
        return Solver(
            spacing_mm=spacing,
            heat_gen_mult=(1.0, 1.0, 1.0, 1.0),
            cooling_mult=(1.0, 1.0, 1.0, 1.0),
            current_I=27.0,
        ).pde_solver()

    T_1 = solve(1.0)
    T_05 = solve(0.5)
    T_025 = solve(0.25)

    d_coarse = T_1 - T_05[::2, ::2]
    d_fine = T_05 - T_025[::2, ::2]

    rel_coarse = np.linalg.norm(d_coarse) / np.linalg.norm(T_05[::2, ::2])
    rel_fine = np.linalg.norm(d_fine) / np.linalg.norm(T_025)

    assert rel_fine < rel_coarse / 3.0  # observed ~6.9x improvement
    assert np.sqrt(np.mean(d_fine**2)) < np.sqrt(np.mean(d_coarse**2))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spacing_mm": 0.0},
        {"spacing_mm": -1.0},
        {"heat_gen_mult": (1.0, 1.0, 1.0)},
        {"cooling_mult": (1.0, 1.0, 1.0, 1.0, 1.0)},
        {"heat_gen_mult": (1.0, 0.0, 1.0, 1.0)},
        {"heat_gen_mult": (1.0, -1.0, 1.0, 1.0)},
        {"cooling_mult": (1.0, 0.0, 1.0, 1.0)},
        {"cooling_mult": (1.0, -0.1, 1.0, 1.0)},
        {"current_I": 0.0},
        {"current_I": -5.0},
    ],
)
def test_invalid_solver_parameters(kwargs):
    with pytest.raises(ValueError):
        Solver(**kwargs)
    
    
    
    
    
    
    
    
    
