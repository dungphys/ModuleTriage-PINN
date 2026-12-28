from dataclasses import dataclass, field
from .geometry import ModuleGeometry, DEFAULT_GEOMETRY, BoundarySide
from .baseline import BaselineParameters, DEFAULT_BASELINE
from scipy.sparse.linalg import splu # sparse direct solver
import scipy.sparse as sp
import numpy as np

@dataclass
class HeatSourceBuilder:
    geometry: ModuleGeometry
    lattice_x: np.ndarray
    lattice_y: np.ndarray
    # cell_id -> fractional control-volume coverage per node, shape (ny, nx)
    cell_weights: dict[int, np.ndarray]= field(init=False, repr=False)
    
    def __post_init__(self) -> None:
        xs = np.asarray(self.lattice_x, dtype=float)
        ys = np.asarray(self.lattice_y, dtype=float)
        hx = xs[1] - xs[0]  # grid spacing in x [mm]
        hy = ys[1] - ys[0]  # grid spacing in y [mm]

        # Each node owns a rectangular control volume 
        # [x - hx/2, x + hx/2] by [y - hy/2, y + hy/2]. 
        x_left = xs - hx / 2.0
        x_right = xs + hx / 2.0
        y_low = ys - hy / 2.0
        y_high = ys + hy / 2.0

        # Compute how much of that control volume
        # lies inside each cell so boundary nodes get fractional weights
        # (0.5 on an edge, 0.25 on a corner) instead of full weight.
        self.cell_weights = {}
        for cell in self.geometry.cells:
            # 1D overlap fraction of each x control volume with the cell
            overlap_x = np.clip(
                np.minimum(x_right, cell.x_max)
                - np.maximum(x_left, cell.x_min),
                0.0,
                None,
            ) / hx
            # 1D overlap fraction of each y control volume with the cell
            overlap_y = np.clip(
                np.minimum(y_high, cell.y_max)
                - np.maximum(y_low, cell.y_min),
                0.0,
                None,
            ) / hy
            # 2D fractional coverage of the node control volume; sums to
            # exactly the geometric cell area when multiplied by hx * hy
            weights = overlap_y[:, None] * overlap_x[None, :]
            if not (weights > 0).any():
                raise ValueError(f"No grid nodes inside cell {cell.cell_id}")
            self.cell_weights[cell.cell_id] = weights
        
    
    def build(self, 
            baseline: BaselineParameters, 
            heat_gen_mult: list[float], 
            current_I: float,
    ) -> np.ndarray:
        ratio_sq = (current_I / baseline.ref_current)**2
        q = np.zeros((len(self.lattice_y), len(self.lattice_x)))
        for cid, weights in self.cell_weights.items():
            # Fractional coverage weighting makes the generated power per
            # cell match its geometric area
            q += weights * (
                baseline.cell_heat_generation[cid-1]
                * heat_gen_mult[cid-1]
                * ratio_sq
            )
        return q
        

@dataclass
class Solver:
    geometry: ModuleGeometry=DEFAULT_GEOMETRY
    baseline: BaselineParameters=DEFAULT_BASELINE
    spacing_mm: float=0.5
    
    # assumed c_j and m_i, and I
    heat_gen_mult: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0) # 
    cooling_mult: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0) # [bot, right, top, left]
    current_I: float = 27 # A
    
    def __post_init__(self)->None:
        if (self.spacing_mm<=0):
            raise ValueError("spacing_mm must be positive")
        if len(self.heat_gen_mult) != 4 :
            raise ValueError("heat_gen_mult must have 4 elements")
        if len(self.cooling_mult) != 4 :
            raise ValueError("cooling_mult must have 4 elements")
        if self.current_I <=0 :
            raise ValueError("current_I should be positive")
        if any(x<=0 for x in self.heat_gen_mult):
            raise ValueError("heat_gen_mult should be positive")
        if any(x<=0 for x in self.cooling_mult):
            raise ValueError("cooling_mult should be positive")
    
    @property
    def nx(self)->int:
        return int(round(self.geometry.length_x / self.spacing_mm)) + 1
    @property
    def ny(self)->int:
        return int(round(self.geometry.length_y / self.spacing_mm)) + 1
    @property
    def lattice_x(self)->list[float]:
        return np.array([
            i*self.spacing_mm for i in range(self.nx)
        ])
    @property
    def lattice_y(self)->list[float]:
        return np.array([
            i*self.spacing_mm for i in range(self.ny)
        ])
    
    @property
    def heat_source(self)->HeatSourceBuilder:
        return HeatSourceBuilder(self.geometry, self.lattice_x, self.lattice_y)

    def _cooling_factor(self, side: BoundarySide, id_xy: int) -> np.ndarray:
        """Effective cooling coefficient along one boundary side [W/(m^2 K)].

        The zone multiplier is weighted by the tangential fractional overlap
        of each node's control segment with the cooling zone.
        """
        zone_side = next(z for z in self.geometry.cooling_zones if z.side == side)
        lo, hi = zone_side.start[id_xy], zone_side.end[id_xy]
        if lo > hi:
            lo, hi = hi, lo
        axis = self.lattice_x if id_xy == 0 else self.lattice_y
        h = axis[1] - axis[0]  # tangential grid spacing [mm]

        # Fraction of each node's tangential control segment
        # [axis - h/2, axis + h/2] that lies inside the cooling zone.
        # Endpoint nodes of a zone therefore get fractional weight
        # (0.5 when the endpoint lands on a grid node) so the
        # effective cooled length equals the geometric zone length.
        zone_frac = np.clip(
            np.minimum(axis + h / 2.0, hi)
            - np.maximum(axis - h / 2.0, lo),
            0.0,
            None,
        ) / h

        return (
            zone_frac
            * self.cooling_mult[zone_side.zone_id - 1]
            * self.baseline.cooling_coefficient[zone_side.zone_id - 1]
        )

    def energy_balance(self, T: np.ndarray | None = None) -> dict[str, float]:
        """Check discrete energy conservation for a solved field.

        Returns generated and cooling-removed power per unit depth [W/m],
        plus the geometric-cell power and relative mismatch. If ``T`` is
        omitted, the current configuration is solved first.
        """
        if T is None:
            T = self.pde_solver()
        T = np.asarray(T, dtype=float)
        if T.shape != (self.ny, self.nx):
            raise ValueError(
                f"T must have shape {(self.ny, self.nx)}, got {T.shape}"
            )

        delta = self.spacing_mm / 1000.0  # [m]
        # Half-width control weights at boundary endpoints along each side
        wx = np.ones(self.nx)
        wy = np.ones(self.ny)
        wx[[0, -1]] = 0.5
        wy[[0, -1]] = 0.5

        q = self.heat_source.build(
            self.baseline, self.heat_gen_mult, self.current_I
        )
        # q already includes fractional cell coverage weights
        generated = delta * delta * float(np.sum(q))

        ratio_sq = (self.current_I / self.baseline.ref_current) ** 2
        geometric = sum(
            q0 * m * cell.area * 1e-6
            for q0, m, cell in zip(
                self.baseline.cell_heat_generation,
                self.heat_gen_mult,
                self.geometry.cells,
            )
        ) * ratio_sq

        T_cool = self.baseline.coolant_temperature
        hc_bottom = self._cooling_factor(BoundarySide.BOTTOM, 0)
        hc_right = self._cooling_factor(BoundarySide.RIGHT, 1)
        hc_top = self._cooling_factor(BoundarySide.TOP, 0)
        hc_left = self._cooling_factor(BoundarySide.LEFT, 1)

        removed = (
            delta * float(np.sum(hc_bottom * wx * (T[0, :] - T_cool)))
            + delta * float(np.sum(hc_top * wx * (T[-1, :] - T_cool)))
            + delta * float(np.sum(hc_left * wy * (T[:, 0] - T_cool)))
            + delta * float(np.sum(hc_right * wy * (T[:, -1] - T_cool)))
        )
        relative_error = abs(removed - generated) / abs(generated)

        return {
            "generated_W_per_m": generated,
            "geometric_W_per_m": float(geometric),
            "removed_W_per_m": removed,
            "relative_error": relative_error,
        }
    
    ## solver
    def pde_solver(self)->np.ndarray:
        '''
        Solving sparse system
        k/dx^2 * (-T_{i-1,j} + T_{i,j} - T_{i-1,j})
        + k/dy^2 * (-T_{i, j-1} + T_{i,j} - T_{i,j+1}) = q(x,y) 
        '''
        
        # 1d matrix builder, in one direction, for insulating boundary (robin added later)
        def _lap1d(n: int, delta: float, k: float) -> tuple[sp.csr_matrix, sp.csr_matrix]:
            main = sp.lil_matrix((n,n)) # empty
            main.setdiag(2*k/delta**2)  # diagonal
            main.setdiag(-k/delta**2, 1) # just above (right neighbor)
            main.setdiag(-k/delta**2, -1) # just below (left neighbor)
            main[0, 0] = k/delta**2 # first node, left boundary
            main[-1, -1] = k/delta**2 # last node, right boundary
            w = sp.eye(n, format="lil") # identity matrix for weights
            w[0,0] = w[-1,-1] = 0.5 # boundary nodes own only half a cell
            return main.tocsr(), w.tocsr() # convert to faster format
        
        # insulating border only
        delta = self.spacing_mm / 1000
        Ax, Wx = _lap1d(self.nx, delta, self.baseline.conductivity)
        Ay, Wy = _lap1d(self.ny, delta, self.baseline.conductivity)
        A0 = sp.kron(Wy, Ax) + sp.kron(Ay, Wx) # x conduction + y conduction
        wx, wy = Wx.diagonal(), Wy.diagonal()
        
        # q(x,y)
        q = self.heat_source.build(self.baseline, self.heat_gen_mult, self.current_I)
        
        # add cooling (Robin)
        hc_bottom = self._cooling_factor(BoundarySide.BOTTOM, 0)
        hc_right = self._cooling_factor(BoundarySide.RIGHT, 1)
        hc_top = self._cooling_factor(BoundarySide.TOP, 0)
        hc_left = self._cooling_factor(BoundarySide.LEFT, 1)
        
        D = np.zeros((self.ny, self.nx))
        # q already includes fractional control-volume weights per cell,
        # so do not multiply by W again 
        B = q.copy()
        
        def _robin(idx, h, w, d, T_inf):
            D[idx] += h*(w/d)
            B[idx] += h*(w/d) * T_inf
        _robin(np.s_[:, 0],  hc_left, wy, delta, self.baseline.coolant_temperature)
        _robin(np.s_[:, -1],  hc_right, wy, delta, self.baseline.coolant_temperature)
        _robin(np.s_[0, :],  hc_bottom, wx, delta, self.baseline.coolant_temperature)
        _robin(np.s_[-1, :],  hc_top, wx, delta, self.baseline.coolant_temperature)    
        
        A = A0 + sp.diags(D.ravel())
        T = splu(
            A.tocsc(), 
            permc_spec="MMD_AT_PLUS_A"
        ).solve(B.ravel()).reshape(self.ny, self.nx)
        
        return T

if __name__ =="__main__":
    solver = Solver()       
    T = solver.pde_solver()
    print(T.max(), T.min(), T.mean())
    diag = solver.energy_balance()
    print(diag["relative_error"])
