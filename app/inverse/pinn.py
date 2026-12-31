"""Inverse PINN model and training loop for ModuleTriage."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from collections.abc import Callable

from app.physics.baseline import BaselineParameters, DEFAULT_BASELINE
from app.physics.geometry import (
    BoundarySide,
    DEFAULT_GEOMETRY,
    ModuleGeometry,
)


class InversePINN(nn.Module):
    def __init__(
        self,
        layers: list[int],
        init_m: list[float],
        init_c: list[float],
        t_cool: float = 25.0,
        t_scale: float = 10.0,
        activation: Callable[[], nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()

        if t_scale <= 0:
            raise ValueError("t_scale must be positive")

        net = []
        for i in range(len(layers) - 1):
            net.append(nn.Linear(layers[i], layers[i + 1]))
            if i < len(layers) - 2:
                net.append(activation())
        self.net = nn.Sequential(*net)

        self.log_m = nn.Parameter(torch.tensor(np.log(init_m), dtype=torch.float32))
        self.log_c = nn.Parameter(torch.tensor(np.log(init_c), dtype=torch.float32))

        # coordinates are expected in mm; normalize to [0, 1] for the network
        self.length_x = float(DEFAULT_GEOMETRY.length_x)
        self.length_y = float(DEFAULT_GEOMETRY.length_y)
        self.t_cool = float(t_cool)
        self.t_scale = float(t_scale)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_norm = x / self.length_x
        y_norm = y / self.length_y
        z = self.net(torch.cat([x_norm, y_norm], dim=1))
        return self.t_cool + self.t_scale * z

    def get_heat_gen_multiplier(self) -> torch.Tensor:
        return torch.exp(self.log_m)

    def get_cooling_multiplier(self) -> torch.Tensor:
        return torch.exp(self.log_c)


def _column_tensor(values: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    return torch.as_tensor(arr, dtype=torch.float32, device=device)

# generate points inside the domain; points in cells and in background
def _sample_collocation_points(
    geometry: ModuleGeometry,
    n_cell_points: int,
    n_background_points: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    # generate points inside cells, total: num_cells * num_cell_points
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for cell in geometry.cells:
        xs.append(rng.uniform(cell.x_min, cell.x_max, n_cell_points))
        ys.append(rng.uniform(cell.y_min, cell.y_max, n_cell_points))
    
    # and in background
    bg_x: list[np.ndarray] = []
    bg_y: list[np.ndarray] = []
    collected = 0
    attempts = 0
    while collected < n_background_points:
        attempts += 1
        if attempts > 1000:
            raise RuntimeError("Could not sample enough background points")
        # generate in batches
        batch = max(2 * (n_background_points - collected), 64)
        ## first in the domain
        x = rng.uniform(0.0, geometry.length_x, batch)
        y = rng.uniform(0.0, geometry.length_y, batch)
        outside = np.ones(batch, dtype=bool)
        ## exclude points in cells
        for cell in geometry.cells:
            inside = (
                (x >= cell.x_min)
                & (x <= cell.x_max)
                & (y >= cell.y_min)
                & (y <= cell.y_max)
            )
            outside &= ~inside
        keep_x = x[outside][: n_background_points - collected]
        keep_y = y[outside][: n_background_points - collected]
        bg_x.append(keep_x)
        bg_y.append(keep_y)
        collected += keep_x.size

    xs.extend(bg_x)
    ys.extend(bg_y)
    return (
        np.concatenate(xs).astype(np.float32)[:, None],
        np.concatenate(ys).astype(np.float32)[:, None],
    )

# sample points on the cooling boundary
def _sample_cooling_boundaries(
    geometry: ModuleGeometry,
    n_per_zone: int,
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    zones: list[dict[str, object]] = []
    for zone in geometry.cooling_zones:
        t = rng.uniform(0.0, 1.0, n_per_zone)
        x = zone.start[0] + t * (zone.end[0] - zone.start[0])
        y = zone.start[1] + t * (zone.end[1] - zone.start[1])
        nx = np.full(n_per_zone, zone.normal[0])
        ny = np.full(n_per_zone, zone.normal[1])
        zones.append(
            {
                "zone_index": zone.zone_id - 1,
                "x": x.astype(np.float32)[:, None],
                "y": y.astype(np.float32)[:, None],
                "nx": nx.astype(np.float32)[:, None],
                "ny": ny.astype(np.float32)[:, None],
            }
        )
    return zones

# sample points on the insulating boundary
def _sample_insulated_boundary(
    geometry: ModuleGeometry,
    n_points: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if n_points <= 0:
        empty = np.zeros((0, 1), dtype=np.float32)
        return empty, empty.copy(), empty.copy(), empty.copy()

    side_specs = (
        (BoundarySide.BOTTOM, geometry.length_x, True),
        (BoundarySide.TOP, geometry.length_x, True),
        (BoundarySide.LEFT, geometry.length_y, False),
        (BoundarySide.RIGHT, geometry.length_y, False),
    )

    segments: list[tuple[BoundarySide, float, float]] = []
    for side, side_length, horizontal in side_specs:
        cooled: list[tuple[float, float]] = []
        for zone in geometry.cooling_zones:
            if zone.side != side:
                continue
            if horizontal:
                a, b = zone.start[0], zone.end[0]
            else:
                a, b = zone.start[1], zone.end[1]
            a = max(0.0, min(a, b))
            b = min(side_length, max(a, b))
            if b > a:
                cooled.append((a, b))

        cooled.sort()
        merged: list[tuple[float, float]] = []
        for a, b in cooled:
            if merged and a <= merged[-1][1] + 1e-12:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))

        cursor = 0.0
        for a, b in merged:
            if a > cursor + 1e-12:
                segments.append((side, cursor, a))
            cursor = max(cursor, b)
        if cursor < side_length - 1e-12:
            segments.append((side, cursor, side_length))

    total_length = sum(b - a for _, a, b in segments)
    if total_length <= 0.0:
        empty = np.zeros((0, 1), dtype=np.float32)
        return empty, empty.copy(), empty.copy(), empty.copy()

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    nxs: list[np.ndarray] = []
    nys: list[np.ndarray] = []

    for side, lo, hi in segments:
        length = hi - lo
        count = max(1, int(round(n_points * length / total_length)))
        tangent = rng.uniform(lo, hi, count)

        if side == BoundarySide.BOTTOM:
            x = tangent
            y = np.zeros(count)
            nx = np.zeros(count)
            ny = np.full(count, -1.0)
        elif side == BoundarySide.TOP:
            x = tangent
            y = np.full(count, geometry.length_y)
            nx = np.zeros(count)
            ny = np.full(count, 1.0)
        elif side == BoundarySide.LEFT:
            x = np.zeros(count)
            y = tangent
            nx = np.full(count, -1.0)
            ny = np.zeros(count)
        else:  # RIGHT
            x = np.full(count, geometry.length_x)
            y = tangent
            nx = np.full(count, 1.0)
            ny = np.zeros(count)

        xs.append(x)
        ys.append(y)
        nxs.append(nx)
        nys.append(ny)

    return (
        np.concatenate(xs).astype(np.float32)[:, None],
        np.concatenate(ys).astype(np.float32)[:, None],
        np.concatenate(nxs).astype(np.float32)[:, None],
        np.concatenate(nys).astype(np.float32)[:, None],
    )


def training_loop(
    model: InversePINN,
    optimizer: torch.optim.Optimizer,
    sensor_points_mm: np.ndarray | torch.Tensor,
    sensor_readings: np.ndarray | torch.Tensor,
    current_I: float,
    *,
    baseline: BaselineParameters = DEFAULT_BASELINE,
    geometry: ModuleGeometry = DEFAULT_GEOMETRY,
    epochs: int = 2000,
    n_cell_points: int = 256,
    n_background_points: int = 1024,
    n_zone_points: int = 128,
    n_insulated_points: int = 256,
    lambda_data: float = 1.0,
    lambda_pde: float = 1.0,
    lambda_bc: float = 1.0,
    lambda_reg: float = 1e-3,
    grad_clip: float | None = 1.0,
    seed: int = 42,
    log_every: int = 100,
    scheduler: object | None = None,
    verbose: bool = True,
) -> dict[str, object]:
    """Train the inverse PINN for one operating snapshot.

    Parameters
    ----------
    model:
        InversePINN instance. Coordinates are in mm.
    optimizer:
        Optimizer over model.parameters().
    sensor_points_mm:
        Array/tensor of shape (n_sensors, 2), positions in mm.
    sensor_readings:
        Array/tensor of shape (n_sensors,) or (n_sensors, 1), in degrees C.
    current_I:
        Operating current in A.
    baseline, geometry:
        Physical and geometric configuration used for residuals.
    epochs:
        Number of full-batch optimization steps.
    scheduler:
        Optional torch scheduler stepped once per epoch without arguments.

    Returns
    -------
    dict with training history, final losses, and estimated multipliers.
    """
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if current_I <= 0:
        raise ValueError("current_I must be positive")
    if (n_cell_points < 1) or (n_background_points < 1) or (n_zone_points < 1):
        raise ValueError("point counts must be positive")
    if n_insulated_points < 0:
        raise ValueError("n_insulated_points must be >= 0")
    if abs(model.t_cool - baseline.coolant_temperature) > 1e-6:
        raise ValueError(
            "model.t_cool must match baseline.coolant_temperature "
            f"({model.t_cool} != {baseline.coolant_temperature})"
        )
    if (
        abs(model.length_x - geometry.length_x) > 1e-6
        or abs(model.length_y - geometry.length_y) > 1e-6
    ):
        raise ValueError("model dimensions must match geometry dimensions")
    if model.log_m.numel() != len(geometry.cells):
        raise ValueError("init_m length must match number of cells")
    if model.log_c.numel() != len(geometry.cooling_zones):
        raise ValueError("init_c length must match number of cooling zones")

    device = model.log_m.device
    rng = np.random.default_rng(seed)

    pts = np.asarray(
        sensor_points_mm.detach().cpu() if isinstance(sensor_points_mm, torch.Tensor) else sensor_points_mm,
        dtype=np.float32,
    )
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("sensor_points_mm must have shape (n_sensors, 2)")

    readings_arr = np.asarray(
        sensor_readings.detach().cpu() if isinstance(sensor_readings, torch.Tensor) else sensor_readings,
        dtype=np.float32,
    ).reshape(-1, 1)
    if readings_arr.shape[0] != pts.shape[0]:
        raise ValueError("sensor_readings length must match number of sensor points")

    sensor_x = _column_tensor(pts[:, 0], device)
    sensor_y = _column_tensor(pts[:, 1], device)
    readings = _column_tensor(readings_arr, device)

    # Fixed collocation points: stratified cell points plus background points.
    col_x_np, col_y_np = _sample_collocation_points(
        geometry, n_cell_points, n_background_points, rng
    )
    col_x = _column_tensor(col_x_np, device)
    col_y = _column_tensor(col_y_np, device)

    cell_masks: list[torch.Tensor] = []
    for cell in geometry.cells:
        mask = (
            (col_x_np[:, 0] >= cell.x_min)
            & (col_x_np[:, 0] <= cell.x_max)
            & (col_y_np[:, 0] >= cell.y_min)
            & (col_y_np[:, 0] <= cell.y_max)
        )
        cell_masks.append(
            torch.as_tensor(mask.astype(np.float32)[:, None], dtype=torch.float32, device=device)
        )

    # Fixed cooling-zone boundary points.
    cooling_zones_np = _sample_cooling_boundaries(geometry, n_zone_points, rng)
    cooling_zones: list[dict[str, object]] = []
    for z in cooling_zones_np:
        cooling_zones.append(
            {
                "zone_index": z["zone_index"],
                "x": _column_tensor(z["x"], device),
                "y": _column_tensor(z["y"], device),
                "nx": _column_tensor(z["nx"], device),
                "ny": _column_tensor(z["ny"], device),
            }
        )

    # Fixed insulated-boundary points.
    ins_x_np, ins_y_np, ins_nx_np, ins_ny_np = _sample_insulated_boundary(
        geometry, n_insulated_points, rng
    )
    ins_x = _column_tensor(ins_x_np, device)
    ins_y = _column_tensor(ins_y_np, device)
    ins_nx = _column_tensor(ins_nx_np, device)
    ins_ny = _column_tensor(ins_ny_np, device)
    has_insulated = ins_x.numel() > 0

    k = float(baseline.conductivity)
    t_cool = float(model.t_cool)
    t_scale = float(model.t_scale)
    ratio_sq = (float(current_I) / float(baseline.ref_current)) ** 2
    q_scale = max(float(q) for q in baseline.cell_heat_generation) * ratio_sq
    length_ref_m = min(geometry.length_x, geometry.length_y) * 1e-3
    flux_scale = q_scale * length_ref_m

    history: list[dict[str, object]] = []
    model.train()

    def _zero_like_requires_grad(base: torch.Tensor) -> torch.Tensor:
        return base.detach().clone().requires_grad_(True)

    def _grad(output: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(
            output, inp, torch.ones_like(output), create_graph=True
        )[0]

    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)

        # Data loss: compare predicted sensor temperatures with readings.
        pred_sensors = model(sensor_x, sensor_y)
        sensor_residual = (pred_sensors - readings) / t_scale
        data_loss = torch.mean(sensor_residual ** 2)

        # PDE loss: -k * laplacian(T) - q = 0.
        x_pde = _zero_like_requires_grad(col_x)
        y_pde = _zero_like_requires_grad(col_y)
        T_pde = model(x_pde, y_pde)
        T_x = _grad(T_pde, x_pde)
        T_y = _grad(T_pde, y_pde)
        T_xx = _grad(T_x, x_pde) * 1e6  # mm^-2 -> m^-2
        T_yy = _grad(T_y, y_pde) * 1e6  # mm^-2 -> m^-2

        m = model.get_heat_gen_multiplier()
        q = torch.zeros_like(T_pde)
        for cell, mask in zip(geometry.cells, cell_masks):
            idx = cell.cell_id - 1
            q = q + (
                mask
                * float(baseline.cell_heat_generation[idx])
                * ratio_sq
                * m[idx]
            )
        pde_residual = (-k * (T_xx + T_yy) - q) / q_scale
        pde_loss = torch.mean(pde_residual ** 2)

        # Cooling boundary loss: -k dT/dn = h * c_j * (T - T_cool).
        c_mult = model.get_cooling_multiplier()
        boundary_losses: list[torch.Tensor] = []
        for zone in cooling_zones:
            idx = int(zone["zone_index"])
            xb = _zero_like_requires_grad(zone["x"])
            yb = _zero_like_requires_grad(zone["y"])
            Tb = model(xb, yb)
            dT_dx_m = _grad(Tb, xb) * 1e3  # mm^-1 -> m^-1
            dT_dy_m = _grad(Tb, yb) * 1e3
            dT_dn = dT_dx_m * zone["nx"] + dT_dy_m * zone["ny"]
            flux = -k * dT_dn
            h_eff = float(baseline.cooling_coefficient[idx]) * c_mult[idx]
            residual = (flux - h_eff * (Tb - t_cool)) / flux_scale
            boundary_losses.append(torch.mean(residual ** 2))

        # Insulated boundary loss: -k dT/dn = 0.
        if has_insulated:
            xi = _zero_like_requires_grad(ins_x)
            yi = _zero_like_requires_grad(ins_y)
            Ti = model(xi, yi)
            dT_dx_m = _grad(Ti, xi) * 1e3
            dT_dy_m = _grad(Ti, yi) * 1e3
            dT_dn = dT_dx_m * ins_nx + dT_dy_m * ins_ny
            residual = (-k * dT_dn) / flux_scale
            boundary_losses.append(torch.mean(residual ** 2))

        if boundary_losses:
            bc_loss = torch.stack(boundary_losses).mean()
        else:
            bc_loss = torch.zeros((), device=device)

        reg_loss = torch.mean(model.log_m ** 2) + torch.mean(model.log_c ** 2)

        total_loss = (
            lambda_data * data_loss
            + lambda_pde * pde_loss
            + lambda_bc * bc_loss
            + lambda_reg * reg_loss
        )

        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"Non-finite loss at epoch {epoch + 1}: "
                f"total={float(total_loss)}, data={float(data_loss)}, "
                f"pde={float(pde_loss)}, bc={float(bc_loss)}"
            )

        total_loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(float(total_loss.detach()))
            else:
                scheduler.step()

        if log_every > 0 and (
            epoch == 0 or (epoch + 1) % log_every == 0 or epoch == epochs - 1
        ):
            sensor_rmse = torch.sqrt(
                torch.mean((pred_sensors.detach() - readings) ** 2)
            )
            record: dict[str, object] = {
                "epoch": epoch + 1,
                "total_loss": float(total_loss.detach()),
                "data_loss": float(data_loss.detach()),
                "pde_loss": float(pde_loss.detach()),
                "bc_loss": float(bc_loss.detach()),
                "reg_loss": float(reg_loss.detach()),
                "sensor_rmse_C": float(sensor_rmse),
                "m": model.get_heat_gen_multiplier().detach().cpu().tolist(),
                "c": model.get_cooling_multiplier().detach().cpu().tolist(),
            }
            history.append(record)
            if verbose:
                print(
                    f"epoch {epoch + 1:5d}/{epochs} | "
                    f"total={record['total_loss']:.4e} | "
                    f"data={record['data_loss']:.4e} | "
                    f"pde={record['pde_loss']:.4e} | "
                    f"bc={record['bc_loss']:.4e} | "
                    f"sensor_rmse={record['sensor_rmse_C']:.4f} C"
                )

    final = history[-1] if history else {}
    return {
        "history": history,
        "losses": {
            key: final.get(key)
            for key in ("total_loss", "data_loss", "pde_loss", "bc_loss", "reg_loss")
        },
        "sensor_rmse_C": final.get("sensor_rmse_C"),
        "multipliers": {
            "cell": model.get_heat_gen_multiplier().detach().cpu().numpy().tolist(),
            "cooling": model.get_cooling_multiplier().detach().cpu().numpy().tolist(),
        },
        "epochs": epochs,
    }
