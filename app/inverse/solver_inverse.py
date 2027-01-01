import numpy as np
from scipy.optimize import least_squares
from dataclasses import replace

from app.inverse.data import get_inputs
from app.physics.baseline import BaselineParameters, DEFAULT_BASELINE
from app.physics.geometry import ModuleGeometry, DEFAULT_GEOMETRY
from app.physics.solver import Solver

def sample_temp_field_at_points(
    temp_field: np.ndarray,
    lattice_x: np.ndarray,
    lattice_y: np.ndarray,
    points_mm: list[tuple[float, float]] | np.ndarray
) -> np.ndarray:
    
    x = np.asarray(lattice_x, dtype=float)
    y = np.asarray(lattice_y, dtype=float)
    temp_field = np.asarray(temp_field, dtype=float)
    points = np.asarray(points_mm, dtype=float)
    
    # bilinear interpolation
    field_values_at_points = np.empty(points.shape[0], dtype=float)
    for i, (xp, yp) in enumerate(points):
        ix = int(np.searchsorted(x, xp) - 1)
        iy = int(np.searchsorted(y, yp) - 1)
        
        ix = min(max(ix, 0), x.size - 2)
        iy = min(max(iy, 0), y.size - 2)
        
        tx = (xp - x[ix]) / (x[ix+1] - x[ix])
        ty = (yp - y[iy]) / (y[iy+1] - y[iy])
        
        # along x
        R1 = temp_field[iy, ix+1] * tx + temp_field[iy,ix] * (1 - tx)
        R2 = temp_field[iy+1, ix+1] * tx + temp_field[iy+1,ix] * (1 - tx)
        
        # along y
        field_values_at_points[i] = ty * R2 + (1 - ty) * R1
    
    return field_values_at_points

def predict_sensor_temp(
    current_A: float,
    heat_gen_mult: tuple[float, ...],
    cooling_mult: tuple[float, ...],
    sensor_points_mm: list[tuple[float, float]] | np.ndarray,
    spacing_mm: float,
    baseline: BaselineParameters = DEFAULT_BASELINE,
    geometry: ModuleGeometry = DEFAULT_GEOMETRY,
) -> np.ndarray:
    # define solver
    solver = Solver(
        geometry= geometry,
        baseline=baseline,
        spacing_mm=spacing_mm,
        heat_gen_mult=heat_gen_mult,
        cooling_mult=cooling_mult,
        current_I=current_A,
    )
    
    temp_field = solver.pde_solver()
    
    return sample_temp_field_at_points(
        temp_field=temp_field,
        lattice_x=solver.lattice_x,
        lattice_y=solver.lattice_y,
        points_mm=sensor_points_mm
    )
    

def fit_scenario(
    record: dict,
    geometry: ModuleGeometry = DEFAULT_GEOMETRY,
    spacing_mm: float=0.5,
    sigma_data_C: float=0.2,
    sigma_prior_log: float=0.2,
    multiplier_bounds: tuple[float, float] = (0.1, 10.0),
    max_nfev: int=1000,
)-> dict:
    if spacing_mm<=0:
        raise ValueError(f"spacing must be positive")
    n_cells = len(geometry.cells)
    n_zones = len(geometry.cooling_zones)
    n_params = n_cells + n_zones
    
    baseline = replace(DEFAULT_BASELINE, 
                    coolant_temperature = float(record["coolant_C"]))
    current_A = float(record["current_A"])
    sensor_points = record["sensor_points_mm"]
    readings = np.asarray(record["sensor_readings_C"], dtype=float)
    
    if readings.shape != (len(sensor_points),):
        raise ValueError("sensors readings and positions are not aligned")
    
    lo, hi = multiplier_bounds
    if lo<=0 or hi <= lo:
        raise ValueError("multiplier_bounds must satisfy 0 < lo < hi")
    
    theta_lower = np.full(n_params, float(np.log(lo))) 
    theta_upper = np.full(n_params, float(np.log(hi)))
    
    theta_zero = np.zeros(n_params) # case m=0, c=0
    
    def _residuals(theta: np.ndarray)-> np.ndarray:
        m = tuple(float(v) for v in np.exp(theta[:n_cells]))
        c = tuple(float(v) for v in np.exp(theta[n_cells:]))
        
        predicted = predict_sensor_temp(
            current_A=current_A,
            heat_gen_mult=m,
            cooling_mult=c,
            sensor_points_mm=sensor_points,
            spacing_mm=spacing_mm,
            baseline=baseline,
            geometry=geometry,
        )
        
        data_residual = (predicted - readings) / sigma_data_C
        prior_residual = theta / sigma_prior_log
        
        return np.concatenate([data_residual, prior_residual])
    
    # solving nonlinear least squares problem
    result = least_squares(
        _residuals,
        theta_zero,
        bounds=(theta_lower, theta_upper),
        method="trf",
        diff_step=1e-4,
        x_scale="jac",
        ftol=1e-6, 
        xtol=1e-6,
        gtol=1e-6,
        max_nfev=max_nfev
    )
    
    m = np.exp(result.x[:n_cells])
    c = np.exp(result.x[n_cells:])
    
    predicted = predict_sensor_temp(
            current_A=current_A,
            heat_gen_mult=tuple(m),
            cooling_mult=tuple(c),
            sensor_points_mm=sensor_points,
            spacing_mm=spacing_mm,
            baseline=baseline,
            geometry=geometry,
        )
    rmse = float(np.sqrt(np.mean((predicted - readings) ** 2)))
    
    return {
        "scenario_id": record["scenario_id"],
        "m": m.tolist(),
        "c": c.tolist(),
        "sensor_rmse_C": rmse,
        "nfev": int(result.nfev),
        "success": bool(result.success),
        "message": result.message,
    }


if __name__ == "__main__":
    for record in get_inputs():
        out = fit_scenario(record)

        print(
            f"{out['scenario_id']:26s} "
            f"m={np.round(out['m'], 2).tolist()} "
            f"c={np.round(out['c'], 2).tolist()} "
            f"rmse={out['sensor_rmse_C']:.3f} C "
            f"nfev={out['nfev']} success={out['success']}"
        )