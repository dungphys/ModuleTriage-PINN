from dataclasses import dataclass

@dataclass(frozen=True)
class BaselineParameters:
    conductivity: float = 2.0 # W/(m.K)
    cell_heat_generation: tuple[float,float,float,float] = (
        20000.0, 
        20000.0, 
        20000.0, 
        20000.0) # W/m^3 per cell at reference current
    ref_current: float = 20.0 # A
    cooling_coefficient: tuple[float,float,float,float] = (
        45.0, 35.0, 45.0, 35.0
    ) # W/(K.m^2) [bot, right, top, left]
    coolant_temperature: float=25.0 # degree C
    
    def __post_init__(self) -> None:
        if self.conductivity <= 0:
            raise ValueError("Conductivity must be positive")
        if self.ref_current <= 0:
            raise ValueError("Reference current must be positive")
        if len(self.cell_heat_generation) != 4:
            raise ValueError("cell_heat_generation should have 4 entries")
        if len(self.cooling_coefficient) != 4:
            raise ValueError("cooling_coefficient should have 4 entries")
        if any(q<=0 for q in self.cell_heat_generation):
            raise ValueError("all cell heat-generation values must be positive")
        if any(h<=0 for h in self.cooling_coefficient):
            raise ValueError("all cooling coefficients must be positive")
        

DEFAULT_BASELINE = BaselineParameters()