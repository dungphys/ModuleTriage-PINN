# ModuleTriage : battery-module thermal fault triage API

**Goal:** Build a small FastAPI service that takes a battery module configuration plus a sparse temperature snapshot and returns a reconstructed 2D temperature field, hotspot location, and ranked cell or cooling-zone faults. The reconstruction is done using physics-informed neural network (PINN).

**Small design:** 2D geometry, 4 cells, 4 cooling zones, 8 sensors, steady-state.

**Data:** No real sensor data available, so synthetic data is used. 

----
# STAGE 1: PHYSICS SOLVERS AND PINN MODELLING


## 1. Physics formulation

### Module design

Consider a 2D rectangular module:
- Domain: $\Omega = [0, L_x] \times [0, L_y]$.
- 04 cell regions inside the module: $\Omega_{i},~ i=1,\dots,4$.
- Four cooling boundary segments: $\Gamma_{i},~ i=1,\dots,4$.
- Remaining boundary (insulated): $\Gamma_{ins}$

![module design](module_design.png)

Following parameters are known:
- module conductivity $k$ (constant)
- baseline heat-generation density of cell $i$: $q_{0,i}$
- baseline cooling coefficient of zone $j$: $h_j$
- coolant temperature $T_{cool}$
- reference current $I_{ref}$, and operating current $I$
- 8 sensor positions $(x_s, y_s)$

Unknowns are:
- temperature field $T(x,y)$
- heat-generation multiplier for each cell $m_i > 0$
- cooling multiplier for each zone $c_j>0$

Criteria: 
- Module is healthy if $m_i=1$ and $c_j=1$ for all cells and zones
- Cell fault: $m_i>1$
- Cooling fault: $c_j<1$
- Stronger cooling than baseline: $c_j>1$ (better flow, better contact, or baseline/model mismatch)
- Less heat than baseline: $m_i<1$ (lower resistance, benign variation, or baseline/model mismatch)

### Governing equation

Steady-state heat conduction inside the module obeys the following Poisson equation:

$$
-k \nabla^2 T = q(x,y),
$$

with the heat source (consider only Joule heating here):

$$
q(x,y) = \sum_{i=1}^{4} q_{0,i} m_i\left(\frac{I}{I_{ref}}\right)^2 {\bf 1}_{\Omega_i}(x, y)
$$

Boundary conditions are different between the cooling zones and the remaining part. In particular,
- On cooling zones (Robin):

$$
k\frac{\partial T}{\partial n} = -c_j h_j (T - T_{cool})
$$

- On the remaining insulating boundary (Dirichlet):

$$
\frac{\partial T}{\partial n} = 0
$$

Here $n$ is the outward normal direction. 

### Sensor measurement model
For sensor s at position $(x_s, y_s)$:

$$
M_s = T(x_s, y_s) + \epsilon_s
$$

or: 

`sensor reading = true temperature at sensor location + measurement error`

### Forward and inverse problems

- **Forward**: given $m_i, c_j$, current, and coolant temperature, solve PDE for $T$.
- **Inverse**: given sensor readings $M_s$, current, and coolant temperature, estimate $T$, $m_i$, and $c_j$

The inverse problem may not be uniquely identifiable because there are 8 unknown multipliers and only 8 sensors, with heat diffusion smoothing their signatures. Regularization and confidence flags are therefore part of the physics design. 


## 2. PINN construction

### 2.1 Network architecture

The PINN uses a fully connected multi-layer perceptron. The input is the sensor or collocation coordinate $(x, y)$ in millimetres, and the output is a dimensionless scalar field $z(x, y)$.

Before entering the network, coordinates are normalized to the module domain:

$$
x_{n} = \frac{x}{L_x},~~~ y_{n} = \frac{y}{L_y}.
$$

![PINN](nn.png) 

The demo architecture uses three hidden layers of 64 neutrons (and four linear layers in total):

`2 -> 64 -> 64 -> 64 -> 1`.

A smooth activation is applied after every hidden layer, but not after the final linear layer. `Tanh` is the default. Other smooth activations such as `Sigmoid`, `SiLU` or `GELU` can be used without changing the rest of the model.

The network output is not the temperature directly. The physical temperature is reconstructed as

$$
T(x,y) = T_{cool} + T_{scale} z(x,y).
$$

$T_{cool}$ is the known coolant reference temperature. $T_{scale}$ converts the dimensionless network output into degrees Celsius and keeps the learned output around $O(1)$. By default, $T_{scale} = 10 {^0}C$.

The model stores the unknown multipliers in log space as learnable parameters:

$$
\log m_i, ~~~ \log c_i
$$

and recovers them with exponential. This enforces these multipliers larger than 0 automatically. Both `log_m` and `log_c` are part of the model parameters, so the optimizer updates the network weights and the multipliers together

### 2.2 Collocation and boundary points

The training points are sampled once before optimization using a fixed random seed, then reused for every epoch.

Cell points are sampled inside each rectangular cell. Background points are sampled inside the module but outside all cells. Cooling points lie on the four cooled boundary segments, and insulated points are distributed along the remaining boundary length. Coordinates are stored in millimetres. Auto-differentiated derivatives are converted to per-metre units before evaluating the physics residuals

### 2.3 PINN loss

Denote predicted values by hatted notation: $\hat{T}, \hat{m}_i, \hat{c}_j$.

**Data loss (dimensionless):**

$$
L_{data} = \frac{1}{N_s} \sum_{s=0}^{N_s} \left( \frac{\hat{T}(x_s,y_s)-M_s}{T_{scale}} \right)^2
$$

**PDE residual:**

$$
R_{pde} = -k\nabla^2 \hat{T} - \sum_{i=1}^{4} q_{0,i} \hat{m}_i\left(\frac{I}{I_{ref}}\right)^2 {\bf 1}_{\Omega_i}(x, y)
$$

rescaled by $q_{scale} = {\rm max}(q_{0,i}) \left(\frac{I}{I_{ref}}\right)^2 $ for a dimensionless residual.

**Cooling boundary residual:**

$$
R_{cool, j} = -k\frac{\partial \hat{T}}{\partial n} - c_j h_j (\hat{T} - T_{cool})
$$

rescaled by $\Phi_{scale}=q_{scale}{\rm min}(L_x, L_y)$.


**Insulated boundary residual:**
$$
R_{ins} = \frac{\partial \hat{T}}{\partial n}
$$

rescaled by $\Phi_{scale}$.

**Total loss:**

$$
L = \lambda_d L_{data} + \lambda_p L_{pde} + \lambda_b L_{bc} + \lambda_r L_{reg}
$$

where:
- $L_{data}$: MSE between $\hat{T}(x_s, y_s)$ and $M_s$
- $L_{pde}$: mean squared PDE residual
- $L_{bc}$: mean squared cooling and insulated boundary residuals
- $L_{reg} = \frac{1}{4}(\sum_{i=1}^4 (\log m_i)^2 + \sum_{i=1}^4 (\log c_i)^2)$
- $\lambda$'s are loss weights.

### 2.4 Training loop

At each epoch the loop:
- Predicts temperatures at the sensor points and computes $L_{\text{data}}$.
- Evaluates the PDE residual at all collocation points.
- Evaluates the cooling and insulated boundary residuals.
- Computes the regularization term.
- Backpropagates the weighted total loss.
- Clips gradients and performs one optimizer step
- Steps a learning-rate scheduler if scheduler not `None`.
- Logs losses, sensor RMSE, and current m, c estimates at the requested interval.

The loop rejects non-finite loss values immediately. The loop returns a dictionary containing:

- `history`: logged snapshots over training,
- `losses`: final loss components,
- `sensor_rmse_C`: final sensor RMSE in degrees Celsius,
- `multipliers`: final cell and cooling multipliers,
- `epochs`: number of epochs run.

### 2.5 Training run

`scripts/train_inverse_demo.py` is the minimal running for the healthy demo scenario. It does the following:

- loads scenario records using `app.inverse.data.get_inputs()`,
- selects the healthy scenario,
- builds a baseline with the scenario coolant temperature,
- creates `InversePINN` with layers [2, 64, 64, 64, 1],
- initializes all multipliers to 1,
- creates the optimizer `torch.optim.Adam(model.parameters(), lr=1e-3)`,
- calls training_loop for 2000 epochs.

The demo runner uses stronger physics weights than the function defaults (100 vs. 1). The sensor positions and readings come from `data/demo_inputs.csv` in canonical S1–S8 geometry order. `data/demo_truth.csv` is not used anywhere in PINN training. These two demo csv are created using `scripts/make_demo_csv.py`. 

Following demo scenarios are used:

- `healthy`: All cells and cooling zone are at baseline, 
    - `m=[1.0, 1.0, 1.0, 1.0]`
    - `c=[1.0, 1.0, 1.0, 1.0]`
- `cell2_hot`: Cell 2 generates extra heat
    - `m=[1.0, 2.0, 1.0, 1.0]`
    - `c=[1.0, 1.0, 1.0, 1.0]`
- `cell24_hot`: Cells 2 and 4 generate extra heat
    - `m=[1.0, 2.0, 1.0, 1.8]`
    - `c=[1.0, 1.0, 1.0, 1.0]`
- `cool1_blocked`: Cooling zone 1 (bottom) degraded
    - `m=[1.0, 1.0, 1.0, 1.0]`
    - `c=[0.5, 1.0, 1.0, 1.0]`
- `cool23_blocked`: Cooling zones 2 and 3 degraded
    - `m=[1.0, 1.0, 1.0, 1.0]`
    - `c=[1.0, 0.5, 0.65, 1.0]`
- `cell2_hot_cool3_blocked`: Combined cell 2 overheating and top cooling degradation
    - `m=[1.0, 2.0, 1.0, 1.0]`
    - `c=[1.0, 1.0, 0.6, 1.0]`
- `cell3_low_heat`: Benign low heat generation in cell 3
    - `m=[1.0, 1.0, 0.7, 1.0]`
    - `c=[1.0, 1.0, 1.0, 1.0]`
- `cool2_improved_cooling`: Benign stronger cooling on zone 2
    - `m=[1.0, 1.0, 1.0, 1.0]`
    - `c=[1.0, 1.3, 1.0, 1.0]`


### 2.5 Current limitation

The joint PINN formulation estimates the temperature field and the multipliers simultaneously through soft penalties. When the PDE and boundary conditions are implemented as soft penalties, the network and the multipliers can compensate for each other. In the healthy scenario, long training runs drifted toward $m \approx 0.65$–$0.7$ and $c \approx 0.58$–$0.7$, even though the true values are all 1. Increasing the PDE and boundary weights does not solve the issue. For this reason, the PINN cannot not currently used as the primary inverse estimator. 

## 3. Alternative: Solver-based Inverse

To remove the above ambiguity, one alternative is: the inverse problem is solved directly with the finite-volume solver. For every candidate $(m, c)$, the solver computes a physically valid temperature field. The multipliers are then fitted so that the solved temperatures at the sensor locations match the measured readings:
```
candidate (m, c)
    -> finite-volume solver
    -> temperature field T(x, y)
    -> bilinear sample at S1..S8
    -> compare with sensor readings
    -> update (m, c)
```

### 3.1 Parameterization

As above, the unknown parameters are stored in log space:

$$
\theta = [\log m_i,\log c_i].
$$

The optimization starts from $\theta=0$ (corresp. healthy baseline). 

### 3.2 Objective

For a candidate $\theta$, the solver returns the temperature field $T_\theta$, which is sampled at the eight sensor positions to give $\hat{y}(\theta)$.

The residual vector passed to `scipy.optimize.least_squares` is

$$
r(\theta) = \begin{bmatrix}
    (\hat{y}(\theta)-y)/\sigma_{data}\\
    \theta/\sigma_{prior}
\end{bmatrix}
$$

and the optimizer minimizes $\frac{1}{2}\lVert r(\theta)\rVert^2$.

- $\sigma_{data}$ is the assumed sensor-noise scale. The demo uses $0.2~^\circ\mathrm{C}$.
- $\sigma_{prior}$ is a broad prior centered at $m_i = c_j = 1$. It stabilizes weakly identifiable directions. It is not a truth constraint.

The finite-volume solver is called once for each residual evaluation, and additional times for the finite-difference Jacobian. Development can use 1.0 mm spacing for speed; final results use 0.5 mm to match the demo data generation.

### 3.3 Fault classification

Classification is separate from parameter estimation. Only fault-direction deviations are reported:

- cell heating fault candidate: $m_i > 1 + \text{margin}$
- cooling fault candidate: $c_j < 1 - \text{margin}$.

For the demo, the thresholds are:
- cell threshold: 1.25
- cooling threshold: 0.8

## 4. Parameter-conditioned PINN construction

### 4.1 Role of new PINN

As mentioned, the previous PINN cannot be used as the primary inverser. This section is to construct another PINN in such a way that it is the primary inference model in this ModuleTriage. At service time (online), the temperature field and the multipliers $m_i, c_j$ are obtained through the PINN; the finite-volume solver is not called for the main inverse path.

The finite-volume solver is used offline for:

- generating physics training data,
- validating the PINN on unseen operating points,
- providing an independent reference for the recovered multipliers and fields.

The primary inference flow is:

```
sensor readings, current, coolant temperature
    -> PINN forward surrogate
    -> optimize m, c to match the readings
    -> classify faults
    -> return multiplier estimates, field, and fault ranking
```

### 4.2 Architecture

The model must predict temperature for arbitrary operating parameters. The inputs now include:

- normalized coordinates $x/L_x$ and $y/L_y$,
- the eight log multipliers $\log m_i$ and $\log c_j$,
- normalized electrical loading $(I/I_{\text{ref}})^2$.

So 11 inputs in total. The coolant temperature enters as a known temperature offset. The network output is the dimensionless temperature rise $z(x,y;m,c,I)$, and the physical temperature is reconstructed as

$$
T(x,y) = T_{cool} + T_{scale} z(x,y;m,c,I).
$$

The demo architecture is:
```
11 inputs -> 64 -> 64 -> 64 -> 1 output
```

with a smooth activator (as above).

### 4.3 Offline training data

The training set is generated once with the finite-volume solver over a parameter domain that covers normal and faulty operations, for example:

$$
m_i \in [0.6, 3.0],~~  c_i \in [0.3, 2.0]
$$

with broad sampling in log space and current covering the operating range.

For each sampled parameter combination, the solver produces a temperature field.
The generator in `scripts/generate_pinn_dataset.py` defaults to 1024 scenarios at 0.5 mm solver spacing. Ten percent of scenarios are anchored at the healthy point $m_i=c_j=1$ so accuracy near the baseline is retained. Each field contains the eight sensor locations, 128 uniformly sampled boundary points, and random interior points (1024 points per field in total) to form the PINN training set:

```bash
python3 -m scripts.generate_pinn_dataset \
    --out data/pinn_dataset.npz \
    --n-scenarios 1024 \
    --points-per-field 1024 \
    --spacing-mm 0.5 \
    --healthy-fraction 0.1 \
    --boundary-points 128
```

The training script holds out 15 percent of scenarios by scenario index for validation and supports warm-starting from an existing checkpoint:

```bash
python3 -m scripts.train_pinn_surrogate \
    --dataset data/pinn_dataset.npz \
    --out data/pinn_surrogate.pt
```

The solver is used only while building this dataset and during validation. The saved PINN is what runs during normal inverse inference.

### 4.4 Physics-informed training objective

The primary training loss is the supervised error between the PINN field and the finite-volume solver field:

$$
L_{field} = \frac{1}{N} \sum_{k=1}^{N} \left( \frac{\hat{T}(x_k,y_k;m,c,I)-T_{solver}(x_k,y_k;m,c,I)}{T_{scale}} \right)^2
$$

The model can additionally be regularized with the physics residuals from the PINN:

$$
L = L_{field} + \lambda_{pde}L_{pde} + \lambda_{bc} L_{bc}
$$

Importantly, the training stage does not jointly optimize the multipliers. They are inputs during training. 

### 4.5 Primary inverse at inference

For a new sensor snapshot:

1. Fix the trained PINN in evaluation mode.
2. Set $T_{\text{cool}}$ and current from the scenario.
3. Initialize $\log m_i = 0$ and $\log c_j = 0$, corresponding to $m_i = c_j = 1$.
4. Optimize the eight log multipliers through the frozen PINN to minimize

$$
L_{inv} = \frac{1}{N_s} \sum_{s=1}^{N_s} \left( \frac{\hat{T}_{PINN}(x_s,y_s;m,c,I)-M_s}{\sigma_{data}} \right)^2 + \frac{1}{N_p} \sum_{k=1}^{N_p} \left(\frac{\theta_k}{\sigma_{prior}}\right)^2
$$

where $N_p$ is the number of optimized multipliers (8). 

5. Use the recovered multipliers for fault classification.
6. Optionally evaluate the PINN temperature field over a dense grid for the returned temperature map.

### 4.6 Checkpoint loading and held-out field validation

`load_surrogate_checkpoint(path)` in `app/inverse/surrogate.py` rebuilds the network from checkpoint metadata, verifies the model identity, activation, reference current, and temperature scale, loads the state dict strictly, and returns `(model, metadata)` with the model in evaluation mode.

Held-out field validation is performed by `scripts/validate_surrogate.py`.
It samples parameter combinations with an independent seed, solves their
full finite-volume fields at 0.5 mm spacing,
and evaluates the surrogate at every grid point, including boundaries and interior locations rather than the sampled training points:

```bash
python3 -m scripts.validate_surrogate \
    --checkpoint data/pinn_surrogate.pt \
    --n-scenarios 16 \
    --spacing-mm 0.5 \
    --seed 2027 \
    --out data/surrogate_field_validation.json
```

The script prints per-scenario RMSE, MAE, and maximum absolute error and writes the complete report to the data directory.

Validation on the original checkpoint (training `val_rmse_C = 0.2339 degC`) gave an overall dense held-out field RMSE of `0.2136 degC`, median per-scenario RMSE `0.1608 degC`, and worst-scenario RMSE `0.4477 degC`. This is a bit not so good for the primary inverse model, particularly near extrapolated parameter corners.
The dataset generator is therefore expanded to 1024 scenarios with healthy anchors and sensor/boundary coverage, and the model is retrained from the previous checkpoint. The resulting checkpoint gives:

| metric | before | after |
|---|---:|---:|
| dense held-out field RMSE | 0.2136 C | 0.1794 C |
| dense held-out field MAE | 0.1547 C | 0.1316 C |
| mean per-scenario RMSE | 0.1846 C | 0.1590 C |
| median per-scenario RMSE | 0.1608 C | 0.1377 C |
| worst per-scenario RMSE | 0.4477 C | 0.3793 C |

On the eight demo parameter sets the updated surrogate reaches 0.070-0.100 C
field RMSE (healthy: 0.0746 C). The overall 0.1794 C dense-field RMSE, median
0.1377 C, and sub-0.1 C errors near the demo operating region are accepted for
the primary model. The remaining worst cases are simultaneous extreme faults
near the corners of the training domain (for example `heldout_014` at
`0.3793 C`), which should be monitored rather than hidden by the average.
