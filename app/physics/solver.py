from dataclasses import dataclass, field
from functools import cached_property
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
    cell_masks: dict[int, np.ndarray]= field(init=False, repr=False)
    
    def __post_init__(self) -> None:
        xs = np.asarray(self.lattice_x, dtype=float)
        ys = np.asarray(self.lattice_y, dtype=float)
        
        self.cell_masks = {}
        for cell in self.geometry.cells:
            mask = (
                (xs[None, :] >= cell.x_min)
                & (xs[None, :] <= cell.x_max)
                & (ys[:, None] >= cell.y_min)
                & (ys[:, None] <= cell.y_max)
            )
            if not mask.any():
                raise ValueError(f"No grid nodes inside cell {cell.cell_id}")
            self.cell_masks[cell.cell_id] = mask
        
    
    def build(self, 
            baseline: BaselineParameters, 
            heat_gen_mult: list[float], 
            current_I: float,
    ) -> np.ndarray:
        ratio_sq = (current_I / baseline.ref_current)**2
        q = np.zeros((len(self.lattice_y), len(self.lattice_x)))
        for cid, mask in self.cell_masks.items():
            q[mask] = (baseline.cell_heat_generation[cid-1]
                       * heat_gen_mult[cid-1] * ratio_sq)
        return q
        

@dataclass
class Solver:
    geometry: ModuleGeometry=DEFAULT_GEOMETRY
    baseline: BaselineParameters=DEFAULT_BASELINE
    spacing_mm: float=0.5
    
    # assumed c_j and m_i, and I
    heat_gen_mult: tuple[float, ...] = (1.0, 1.2, 1.05, 1.0) # 
    cooling_mult: tuple[float, ...] = (0.73, 1.0, 1.0, 0.98) # [bot, right, top, left]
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
    
    @cached_property
    def heat_source(self)->HeatSourceBuilder:
        return HeatSourceBuilder(self.geometry, self.lattice_x, self.lattice_y)
    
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
        W = sp.kron(Wy, Wx) # 2D weights: 1 inside, 0.5 edges, 0.25 corners
        wx, wy = Wx.diagonal(), Wy.diagonal()
        
        # q(x,y)
        q = self.heat_source.build(self.baseline, self.heat_gen_mult, self.current_I)
        
        # add cooling (Robin)
        ## helper: get cooling zones factor
        def _get_cooling_factor(n: int, side: str, id_xy: int)->np.ndarray:
            hc = np.zeros(n)
            zone_side = next(z for z in self.geometry.cooling_zones if z.side == side)
            lo, hi = zone_side.start[id_xy], zone_side.end[id_xy]
            if id_xy == 0:
                axis = self.lattice_x
            else:
                axis = self.lattice_y
            hc[
                (axis >= lo) 
                & (axis <= hi)
            ] = self.cooling_mult[zone_side.zone_id-1] * self.baseline.cooling_coefficient[zone_side.zone_id-1]    
            return hc
        hc_bottom = _get_cooling_factor(self.nx, BoundarySide.BOTTOM, 0)
        hc_right = _get_cooling_factor(self.ny, BoundarySide.RIGHT, 1)
        hc_top = _get_cooling_factor(self.nx, BoundarySide.TOP, 0)
        hc_left = _get_cooling_factor(self.ny, BoundarySide.LEFT, 1)
        
        D = np.zeros((self.ny, self.nx))
        B = (W @ q.ravel()).reshape(self.ny, self.nx)
        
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
