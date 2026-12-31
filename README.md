# ModuleTriage : battery-module thermal fault triage API

**Goal:** Build a small FastAPI service that takes a battery module configuration plus a sparse temperature snapshot and returns a reconstructed 2D temperature field, hotspot location, and ranked cell or cooling-zone faults. The reconstruction is done using physics-informed neural network (PINN).

**Small design:** 2D geometry, 4 cells, 4 cooling zones, 8 sensors, steady-state.

**Data:** No real sensor data available, so I use synthetic data. 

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

### PINN parameterization and loss

To ensure the positivity of the multipliers, we use log transform

$$
\alpha_i = \log m_i, ~~\gamma_j = \log c_j
$$

Denote predicted values by hatted notation: $\hat{T}, \hat{m}_i, \hat{c}_j$.

**PDE residual:**

$$
R_{pde} = -k\nabla^2 \hat{T} - \sum_{i=1}^{4} q_{0,i} \hat{m}_i\left(\frac{I}{I_{ref}}\right)^2 {\bf 1}_{\Omega_i}(x, y)
$$

**Cooling boundary residual:**

$$
R_{cool, j} = -k\frac{\partial \hat{T}}{\partial n} - c_j h_j (\hat{T} - T_{cool})
$$

**Insulated boundary residual:**
$$
R_{ins} = \frac{\partial \hat{T}}{\partial n}
$$

**Total loss:**

$$
L = \lambda_d L_{data} + \lambda_p L_{pde} + \lambda_b L_{bc} + \lambda_r L_{reg}
$$

where:
- $L_{data}$: MSE between $\hat{T}(x_s, y_s)$ and $M_s$
- $L_{pde}$: mean squared PDE residual
- $L_{bc}$: mean squared cooling and insulated boundary residuals
- $L_{reg} = \frac{1}{8}(\sum_i \alpha_i^2 + \sum_j \gamma_j^2)$
- $\lambda$'s are loss weights.


## 2. PINN construction

The network model receives the 2D positions ($x$, $y$) in the domain as the input and return the temperature. I use a network of hidden layers combined with nonlinear activation layers (`tanh`) in between (not after the final output layer, otherwise, to strict). Because this is PINN, derivatives of the network output are needed, we use differential nonlinear activation such as `tanh`, `Sigmoid`, `Softplus`, or `GELU`, instead of `ReLU`. 

The inputs are normalized to the dimensions of the domain. In principle, the network can predict temperature directly. But this is costly. First we have a fixed baseline (coolant temperature), so spending network power to predict this is kind of waste. Second, certain activation functions are bounded, use a scaling temperature will be better for numerical scale. 

