from typing import Callable
from app.physics.geometry import DEFAULT_GEOMETRY

import torch
from torch import nn

T_SCALE = 10.0


def temperature_from_z(
    z: torch.Tensor,
    coolant_C: float | torch.Tensor,
    t_scale: float = T_SCALE,
) -> torch.Tensor:
    """Convert the dimensionless surrogate output to temperature in degC."""
    return coolant_C + t_scale * z


class SurrogatePINN(nn.Module):
    def __init__(
        self,
        layers: list[int],
        ref_current: float=20.0,
        activation: Callable[[], nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()

        if ref_current <=0:
            raise ValueError("Reference current should be positive")
        if len(layers)<=2:
            raise ValueError("There should be at least one hidden layer")
        if layers[0] != 11:
            raise ValueError("SurrogatePINN expects 11 inputs")
        if layers[-1] != 1:
            raise ValueError("SurrogatePINN expects one output")
        net = []
        for i in range(len(layers)-1):
            net.append(nn.Linear(layers[i], layers[i+1]))
            if i < len(layers)-2:
                net.append(activation())
        self.net = nn.Sequential(*net)
        
        # coordinates are expected in mm; normalize to [0, 1] for the network
        self.length_x = float(DEFAULT_GEOMETRY.length_x)
        self.length_y = float(DEFAULT_GEOMETRY.length_y)
        
        self.ref_current = float(ref_current)
    
    def forward(
        self,
        x_mm: torch.Tensor,
        y_mm: torch.Tensor,
        log_m: torch.Tensor,
        log_c: torch.Tensor,
        current_A: torch.Tensor,
    )-> torch.Tensor:
        if current_A.ndim == 0:
            current_A = current_A.reshape(1, 1).expand_as(x_mm)
        x_norm = x_mm / self.length_x
        y_norm = y_mm / self.length_y
        current_norm = (current_A / self.ref_current)**2
        z = self.net(torch.cat([x_norm, y_norm, log_m, log_c, current_norm], dim=1))
        return z
        
            