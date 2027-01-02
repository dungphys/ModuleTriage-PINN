import numpy as np
import math
import torch
from app.inverse.surrogate import SurrogatePINN, T_SCALE


def invert_with_pinn(
    record: dict,
    model: SurrogatePINN,
    sigma_data_C: float=0.2,
    sigma_prior_log: float=0.2,
    multiplier_bounds: tuple[float, float] = (0.1, 10.0),
    seed: int=42,
) -> dict:
    # validate the record
    required_fields= ["scenario_id", "coolant_C", "current_A", "sensor_points_mm", "sensor_readings_C"]
    for f in required_fields:
        if f not in record:
            raise ValueError(f"{f} not in the record")
    try:
        current_A = float(record["current_A"])
    except (TypeError, ValueError) as exc:
        raise ValueError("current_A must be a finite positive number") from exc
    if not math.isfinite(current_A) or current_A <= 0:
        raise ValueError("current_A must be a finite positive number")    
    
    try:
        coolant_C = float(record["coolant_C"])
    except (TypeError, ValueError) as exc:
        raise ValueError("coolant_C must be a finite number") from exc
    if not math.isfinite(coolant_C):
        raise ValueError("coolant_C must be finite")
    
    points_np = np.asarray(record["sensor_points_mm"], dtype=float)
    if points_np.ndim != 2 or points_np.shape[1] != 2 or points_np.shape[0] == 0:
        raise ValueError("sensor_points_mm must be a non-empty (N, 2) array")
    if not np.isfinite(points_np).all():
        raise ValueError("sensor positions must be finite")

    readings_np = np.asarray(record["sensor_readings_C"], dtype=float)
    if readings_np.shape != (points_np.shape[0],):
        raise ValueError("sensor readings and positions do not align")
    if not np.isfinite(readings_np).all():
        raise ValueError("sensor readings must be finite")
    
    # model check
    if model is None:
        raise ValueError("A trained SurrogatePINN model must be supplied")
    if not isinstance(model, SurrogatePINN):
        raise TypeError("model must be a SurrogatePINN from trained checkpoint")
    
    # other checks
    if not math.isfinite(sigma_data_C) or sigma_data_C <=0:
        raise ValueError("sigma data should be positive and finite")
    if not math.isfinite(sigma_prior_log) or sigma_prior_log <=0:
        raise ValueError("sigma prior log  should be positive and finite")
    
    lo, hi = multiplier_bounds
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0 or hi <= lo:
        raise ValueError("multiplier_bounds must satisfy 0 < lo < hi")

    log_lower = math.log(lo)
    log_upper = math.log(hi)
    
    torch.manual_seed(seed)
    # put the model in evaluation mode and freeze surrogate weights
    model.eval()
    model.requires_grad_(False)
    
    # put the model in the prediction mode
    device = next(model.parameters()).device
    # init log m and log c at healthy baseline 
    initial_log = min(max(0.0, log_lower), log_upper)

    log_m = torch.full(
        (4,), initial_log, dtype=torch.float32, device=device, requires_grad=True   
    )
    log_c = torch.full(
        (4,), initial_log, dtype=torch.float32, device=device, requires_grad=True
    )
    # Adam optimizer with only log params
    optimizer = torch.optim.Adam([log_m, log_c], lr=1e-2)
    n_sensors = points_np.shape[0]
    points = torch.as_tensor(
        points_np, dtype=torch.float32, device=device
    )
    x_sensor = points[:, 0:1]
    y_sensor = points[:, 1:2]
    readings = torch.as_tensor(
        readings_np, dtype=torch.float32, device=device
    ).reshape(-1, 1)

    current_batch = torch.full_like(x_sensor, current_A)

    max_iter = 400
    patience = 40
    min_delta = 1e-6
    best_loss = float("inf")
    best_iter = 0
    best_log_m = None
    best_log_c = None
    iterations_without_improvement = 0
    message = "Maximum number of iterations reached"
    converged = False
    iterations_run = 0
    with torch.enable_grad():
        for step in range(1,max_iter+1):
            iterations_run = step
            # clear gradient left from the last iter
            optimizer.zero_grad(set_to_none=True)
            
            # repeat 
            log_m_batch = log_m.unsqueeze(0).expand(n_sensors, -1)
            log_c_batch = log_c.unsqueeze(0).expand(n_sensors, -1)
            
            # model prediction
            z_pred = model(
                x_sensor,
                y_sensor,
                log_m_batch,
                log_c_batch,
                current_batch
            )
            
            # real temp
            temperature_pred = coolant_C + T_SCALE * z_pred
            
            # sensor data loss
            data_loss = torch.mean(
                ((temperature_pred-readings)/sigma_data_C)**2
            )
            
            # weak prior
            log_mult = torch.cat([log_m, log_c])
            prior_loss = torch.mean(
                (log_mult / sigma_prior_log)**2
            )

            loss = data_loss + prior_loss
            
            current_loss = float(loss.detach().cpu())
            if not math.isfinite(current_loss):
                message = f"Stopped at iteration {step}: non-finite loss"
                break
            # check if improved
            if current_loss < best_loss - min_delta:
                best_loss = current_loss
                best_iter = step
                best_log_m = log_m.detach().clone()
                best_log_c = log_c.detach().clone()
                iterations_without_improvement = 0
            else:
                iterations_without_improvement += 1
            
            loss.backward()
            
            # update the eight log mult
            optimizer.step()
            
            with torch.no_grad():
                log_m.clamp_(log_lower, log_upper)
                log_c.clamp_(log_lower, log_upper)
            
            if iterations_without_improvement >= patience:
                converged = True
                message = (
                    f"Stopped after {step} iterations. No improvement"
                    f"for {patience} iterations."
                )
                break
    
    if best_log_m is None:
        return {
            "scenario_id": record["scenario_id"],
            "m": None,
            "c": None,
            "sensor_rmse_C": None,
            "nfev": iterations_run,
            "success": False,
            "message": "Optimization did not produce a finite result",
        }

    with torch.no_grad():
        log_m.copy_(best_log_m)
        log_c.copy_(best_log_c)
        log_m_batch = log_m.unsqueeze(0).expand(n_sensors, -1)
        log_c_batch = log_c.unsqueeze(0).expand(n_sensors, -1)
        
        z_final = model(
            x_sensor,
            y_sensor,
            log_m_batch,
            log_c_batch,
            current_batch,
        )
        temperature_final = coolant_C + T_SCALE * z_final

        sensor_rmse_C = float(
            torch.sqrt(
                torch.mean((temperature_final - readings) ** 2)
            ).cpu()
        )
        
    success = bool(
        math.isfinite(sensor_rmse_C)
        and math.isfinite(best_loss)
    )
        
    m = torch.exp(log_m.detach()).cpu().numpy()
    c = torch.exp(log_c.detach()).cpu().numpy()       
        
    return ({
            "scenario_id": record["scenario_id"],
            "m": m.tolist(),
            "c": c.tolist(),
            "sensor_rmse_C": sensor_rmse_C, 
            "nfev": iterations_run,
            "success": success, 
            "message": message,
    })
    