from pathlib import Path
from typing import Callable

import torch
from torch import nn

from app.physics.geometry import DEFAULT_GEOMETRY

T_SCALE = 10.0

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
}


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
        ref_current: float = 20.0,
        activation: Callable[[], nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()

        if ref_current <= 0:
            raise ValueError("Reference current should be positive")
        if len(layers) <= 2:
            raise ValueError("There should be at least one hidden layer")
        if layers[0] != 11:
            raise ValueError("SurrogatePINN expects 11 inputs")
        if layers[-1] != 1:
            raise ValueError("SurrogatePINN expects one output")
        net = []
        for i in range(len(layers) - 1):
            net.append(nn.Linear(layers[i], layers[i + 1]))
            if i < len(layers) - 2:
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
    ) -> torch.Tensor:
        if current_A.ndim == 0:
            current_A = current_A.reshape(1, 1).expand_as(x_mm)
        x_norm = x_mm / self.length_x
        y_norm = y_mm / self.length_y
        current_norm = (current_A / self.ref_current) ** 2
        z = self.net(torch.cat([x_norm, y_norm, log_m, log_c, current_norm], dim=1))
        return z


def load_surrogate_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[SurrogatePINN, dict]:
    """Load a trained SurrogatePINN checkpoint and its metadata.

    The checkpoint must have been written with ``model_state_dict`` and
    ``metadata`` keys. The metadata must identify the architecture, activation,
    reference current, and temperature scale used during training.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Surrogate checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Surrogate checkpoint must be a dictionary")

    missing = [
        key
        for key in ("model_state_dict", "metadata")
        if key not in checkpoint
    ]
    if missing:
        raise ValueError(f"Surrogate checkpoint missing key(s): {missing}")

    metadata = checkpoint["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("Surrogate checkpoint metadata must be a dictionary")
    if metadata.get("model") != "SurrogatePINN":
        raise ValueError(
            "Surrogate checkpoint metadata must identify model 'SurrogatePINN'"
        )

    required_metadata = ("layers", "activation", "ref_current", "t_scale")
    missing_metadata = [key for key in required_metadata if key not in metadata]
    if missing_metadata:
        raise ValueError(
            f"Surrogate checkpoint metadata missing key(s): {missing_metadata}"
        )

    layers = metadata["layers"]
    if (
        not isinstance(layers, (list, tuple))
        or len(layers) < 3
        or any(not isinstance(width, int) for width in layers)
    ):
        raise ValueError("Surrogate checkpoint metadata has invalid 'layers'")

    activation_name = metadata["activation"]
    if not isinstance(activation_name, str):
        raise ValueError("Surrogate checkpoint metadata has invalid 'activation'")
    activation_key = activation_name.lower()
    if activation_key not in ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {activation_name!r}; expected one of "
            f"{sorted(ACTIVATIONS)}"
        )

    t_scale = float(metadata["t_scale"])
    if abs(t_scale - T_SCALE) > 1e-6:
        raise ValueError(
            f"Checkpoint t_scale={t_scale} does not match T_SCALE={T_SCALE}"
        )

    state_dict = checkpoint["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError("Surrogate checkpoint state dict must be a dictionary")

    model = SurrogatePINN(
        layers=list(layers),
        ref_current=float(metadata["ref_current"]),
        activation=ACTIVATIONS[activation_key],
    )
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ValueError("Surrogate checkpoint state dict is incompatible") from exc
    model.to(map_location)
    model.eval()
    return model, dict(metadata)
