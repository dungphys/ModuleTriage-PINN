# HeatTrace : PINN-based 1D heat reconstruction API

A small FastAPI service that accepts sparse temperature-sensor data, trains a physics-informed neural network (PINN) using the 1D heat equation, and returns the following:
- reconstruct temperature field $H(x, t)$,
- an estimated thermal diffusivity $\alpha$,
- training/validation metrics.

## 1. Physics problem

The 1D heat equation reads
$$
\frac{\partial H}{\partial t} = \alpha \frac{\partial^2 H}{\partial x^2},  ~~~~~ x \in [0,L],~ t\in [0,T]
$$

Assumptions:
- one-dimensional 
- homogeneous material
- unknown constant thermal diffusivity $\alpha$
- data: few sensors at fixed $x$ (now synthetic data only)
- Initial condition and boundary conditions are known

## 2. PINN construction


