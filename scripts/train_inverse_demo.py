from app.inverse.data import get_inputs
from app.inverse.pinn import InversePINN, training_loop
from app.physics.baseline import BaselineParameters
import torch

SCENARIO = "healthy"
EPOCHS = 2000
SEED = 42


def run_scenarios():
    torch.manual_seed(SEED)
    records = get_inputs()
    selected_record = None
    for r in records:
        if r['scenario_id'] == SCENARIO:
            selected_record = r
    baseline = BaselineParameters(coolant_temperature=selected_record['coolant_C'])
    model = InversePINN(
        layers = [2, 64, 64, 64, 1],
        init_m = [1.0, 1.0, 1.0, 1.0],
        init_c = [1.0, 1.0, 1.0, 1.0],
        t_cool=selected_record['coolant_C'],
        t_scale=10
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    result = training_loop(
        model,
        optimizer,
        sensor_points_mm=selected_record["sensor_points_mm"],
        sensor_readings=selected_record["sensor_readings_C"],
        current_I = selected_record["current_A"],
        baseline=baseline,
        lambda_pde=1,
        lambda_bc=1,
        epochs=EPOCHS,
        seed=SEED,
        log_every=100
    )
    
    return {
        "scenario": SCENARIO,
        "epochs run": result["epochs"],
        "final total loss": result["losses"]["total_loss"],
        "sensor_rmse_C": result["sensor_rmse_C"] ,
        "cell_multipliers": result["multipliers"]["cell"],
        "cooling_multipliers": result["multipliers"]["cooling"]
    }

if __name__ == "__main__":
    print(run_scenarios())