"""Train the parameter-conditioned PINN surrogate on solver-generated data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.inverse.surrogate import (
    ACTIVATIONS,
    SurrogatePINN,
    T_SCALE,
    load_surrogate_checkpoint,
)
from app.inverse.surrogate_data import load_surrogate_data

def prepare_tensors(
    data: dict[str, np.ndarray],
    val_fraction: float,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, object]]:
    """Flatten the dataset and split train/validation by scenario."""
    required = ("log_m", "log_c", "current_A", "x_mm", "y_mm", "z")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Dataset is missing required keys: {missing}")

    x_mm = np.asarray(data["x_mm"], dtype=np.float32)
    y_mm = np.asarray(data["y_mm"], dtype=np.float32)
    z = np.asarray(data["z"], dtype=np.float32)
    log_m = np.asarray(data["log_m"], dtype=np.float32)
    log_c = np.asarray(data["log_c"], dtype=np.float32)
    current_A = np.asarray(data["current_A"], dtype=np.float32)

    if x_mm.ndim != 2:
        raise ValueError(f"x_mm must have shape (n_scenarios, points), got {x_mm.shape}")
    n_scenarios, points_per_field = x_mm.shape

    if y_mm.shape != x_mm.shape or z.shape != x_mm.shape:
        raise ValueError("x_mm, y_mm, and z must have the same shape")
    if log_m.shape != (n_scenarios, 4):
        raise ValueError(f"log_m must have shape {(n_scenarios, 4)}, got {log_m.shape}")
    if log_c.shape != (n_scenarios, 4):
        raise ValueError(f"log_c must have shape {(n_scenarios, 4)}, got {log_c.shape}")
    if current_A.shape != (n_scenarios,):
        raise ValueError(f"current_A must have shape {(n_scenarios,)}, got {current_A.shape}")
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must be between 0 and 1")

    dataset_t_scale = float(np.asarray(data.get("t_scale", T_SCALE)))
    if not np.isclose(dataset_t_scale, T_SCALE):
        raise ValueError(
            f"Dataset t_scale={dataset_t_scale} does not match T_SCALE={T_SCALE}"
        )

    if n_scenarios < 2:
        raise ValueError("Dataset must contain at least 2 scenarios for a train/val split")

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_scenarios)
    n_val = max(1, int(round(val_fraction * n_scenarios)))
    if n_val >= n_scenarios:
        n_val = n_scenarios - 1
    val_ids = np.zeros(n_scenarios, dtype=bool)
    val_ids[order[:n_val]] = True

    n_rows = n_scenarios * points_per_field
    scenario_ids = np.repeat(np.arange(n_scenarios), points_per_field)

    flat = {
        "x_mm": x_mm.reshape(n_rows, 1),
        "y_mm": y_mm.reshape(n_rows, 1),
        "log_m": np.repeat(log_m, points_per_field, axis=0),
        "log_c": np.repeat(log_c, points_per_field, axis=0),
        "current_A": np.repeat(current_A, points_per_field).reshape(n_rows, 1),
        "z": z.reshape(n_rows, 1),
    }
    tensors = {key: torch.from_numpy(value) for key, value in flat.items()}

    row_is_val = val_ids[scenario_ids]
    train_tensors = {key: value[~row_is_val] for key, value in tensors.items()}
    val_tensors = {key: value[row_is_val] for key, value in tensors.items()}

    meta = {
        "n_scenarios": n_scenarios,
        "n_train_scenarios": int(n_scenarios - n_val),
        "n_val_scenarios": int(n_val),
        "points_per_field": points_per_field,
        "spacing_mm": float(np.asarray(data.get("spacing_mm", 0.0))),
        "healthy_fraction": float(np.asarray(data.get("healthy_fraction", 0.0))),
        "n_healthy_anchors": int(np.asarray(data.get("n_healthy_anchors", 0))),
        "sensor_points_per_field": int(
            np.asarray(data.get("sensor_points_per_field", 0))
        ),
        "boundary_points_per_field": int(
            np.asarray(data.get("boundary_points_per_field", 0))
        ),
    }
    return train_tensors, val_tensors, meta


def make_loader(
    tensors: dict[str, torch.Tensor],
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        tensors["x_mm"],
        tensors["y_mm"],
        tensors["log_m"],
        tensors["log_c"],
        tensors["current_A"],
        tensors["z"],
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def evaluate(model: SurrogatePINN, loader: DataLoader) -> float:
    """Return RMSE in z-units for the given loader."""
    model.eval()
    squared_error = 0.0
    n_values = 0
    for x_mm, y_mm, log_m, log_c, current_A, z in loader:
        prediction = model(x_mm, y_mm, log_m, log_c, current_A)
        squared_error += torch.sum((prediction - z) ** 2).item()
        n_values += prediction.numel()
    return float(np.sqrt(squared_error / max(n_values, 1)))


def train(args: argparse.Namespace) -> dict[str, float]:
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if args.lr <= 0:
        raise ValueError("lr must be positive")
    if args.patience < 0:
        raise ValueError("patience must be non-negative")
    if args.activation not in ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {sorted(ACTIVATIONS)}, got {args.activation!r}"
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = load_surrogate_data(args.dataset)
    train_tensors, val_tensors, meta = prepare_tensors(
        data, val_fraction=args.val_fraction, seed=args.seed
    )

    train_loader = make_loader(train_tensors, args.batch_size, shuffle=True)
    val_loader = make_loader(val_tensors, args.batch_size, shuffle=False)

    layers = [11, 64, 64, 64, 1]
    model = SurrogatePINN(
        layers=layers,
        ref_current=args.ref_current,
        activation=ACTIVATIONS[args.activation],
    )
    if args.init_checkpoint is not None:
        initial_model, initial_metadata = load_surrogate_checkpoint(
            args.init_checkpoint
        )
        if list(initial_metadata["layers"]) != layers:
            raise ValueError(
                "Initial checkpoint layers do not match the training architecture"
            )
        if initial_metadata["activation"].lower() != args.activation:
            raise ValueError(
                "Initial checkpoint activation does not match --activation"
            )
        if not np.isclose(
            float(initial_metadata["ref_current"]), float(args.ref_current)
        ):
            raise ValueError(
                "Initial checkpoint ref_current does not match --ref-current"
            )
        model.load_state_dict(initial_model.state_dict())
        print(f"Initialized model weights from {args.init_checkpoint}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_rmse_z = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    print(
        f"Training SurrogatePINN on {meta['n_train_scenarios']} scenarios "
        f"({len(train_loader.dataset)} points), validating on "
        f"{meta['n_val_scenarios']} scenarios ({len(val_loader.dataset)} points)"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        squared_error = 0.0
        n_values = 0
        for x_mm, y_mm, log_m, log_c, current_A, z in train_loader:
            prediction = model(x_mm, y_mm, log_m, log_c, current_A)
            loss = nn.functional.mse_loss(prediction, z)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            squared_error += torch.sum((prediction.detach() - z) ** 2).item()
            n_values += prediction.numel()

        train_rmse_c = float(np.sqrt(squared_error / max(n_values, 1))) * T_SCALE
        val_rmse_z = evaluate(model, val_loader)
        val_rmse_c = val_rmse_z * T_SCALE

        if val_rmse_z < best_val_rmse_z:
            best_val_rmse_z = val_rmse_z
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "metadata": {
                    "model": "SurrogatePINN",
                    "layers": layers,
                    "activation": args.activation,
                    "ref_current": float(args.ref_current),
                    "t_scale": float(T_SCALE),
                    "spacing_mm": meta["spacing_mm"],
                    "n_scenarios": meta["n_scenarios"],
                    "points_per_field": meta["points_per_field"],
                    "healthy_fraction": meta["healthy_fraction"],
                    "n_healthy_anchors": meta["n_healthy_anchors"],
                    "sensor_points_per_field": meta["sensor_points_per_field"],
                    "boundary_points_per_field": meta["boundary_points_per_field"],
                    "best_epoch": best_epoch,
                    "val_rmse_C": best_val_rmse_z * T_SCALE,
                    "seed": args.seed,
                    "dataset": str(args.dataset),
                    "init_checkpoint": (
                        str(args.init_checkpoint)
                        if args.init_checkpoint is not None
                        else None
                    ),
                },
            }
            torch.save(checkpoint, output_path)
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % args.log_interval == 0 or epoch == args.epochs:
            print(
                f"epoch {epoch:4d}/{args.epochs} | "
                f"train_rmse {train_rmse_c:.4f} C | "
                f"val_rmse {val_rmse_c:.4f} C | "
                f"best {best_val_rmse_z * T_SCALE:.4f} C (epoch {best_epoch})"
            )

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(
                f"Early stopping at epoch {epoch}: no validation improvement "
                f"for {args.patience} epochs"
            )
            break

    best_val_rmse_c = best_val_rmse_z * T_SCALE
    print(
        f"Saved best checkpoint to {output_path} "
        f"(epoch {best_epoch}, val RMSE {best_val_rmse_c:.4f} C)"
    )
    return {
        "best_epoch": float(best_epoch),
        "best_val_rmse_C": best_val_rmse_c,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/pinn_dataset.npz"),
        help="Input .npz dataset produced by scripts.generate_pinn_dataset",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/pinn_surrogate.pt"),
        help="Output checkpoint path",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=400,
        help="Maximum number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Training batch size (number of spatial points)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Adam learning rate",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="Fraction of scenarios held out for validation",
    )
    parser.add_argument(
        "--ref-current",
        type=float,
        default=20.0,
        help="Reference current in amperes used to normalize current",
    )
    parser.add_argument(
        "--activation",
        choices=sorted(ACTIVATIONS),
        default="tanh",
        help="Smooth hidden-layer activation",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Early-stopping patience in epochs; 0 disables early stopping",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Print progress every N epochs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split and weight initialization",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional SurrogatePINN checkpoint for warm-start training",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
