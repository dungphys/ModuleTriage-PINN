from dataclasses import dataclass
from enum import Enum
from random import Random
import math

Point = tuple[float, float]

# Module: domain size
Lx = 120 # mm
Ly = 80  # mm

# Cells
@dataclass(frozen=True)
class CellRegion:
    cell_id: int
    x_min: float
    y_min: float
    x_max: float    
    y_max: float
    
    # validate cell values
    def __post_init__(self) -> None:
        if self.cell_id<1:
            raise ValueError("cell_id must be >= 1")
        if self.x_max <= self.x_min:
            raise ValueError(f"Cell {self.cell_id}: x_max must be greater than x_min")
        if self.y_max <= self.y_min:
            raise ValueError(f"Cell {self.cell_id}: y_max must be greater than y_min")
    
    @property
    def width(self) -> float:
        return (self.x_max - self.x_min)
    
    @property
    def height(self) -> float:
        return (self.y_max - self.y_min)
    
    @property
    def area(self) -> float:
        return (self.width * self.height)
    
    @property
    def center(self) -> Point:
        return (
            (self.x_min + self.x_max) / 2.0,
            (self.y_min + self.y_max) / 2.0,
        )
    
    # check if a point is inside the cell up to some tolerance
    def contains(self, x: float, y: float, tol: float=0.0)->bool:
        return (
            (self.x_min - tol <= x <= self.x_max + tol)
            and (self.y_min - tol <= y <= self.y_max + tol)
        )
    
    # uniformly sample points inside the cell
    def sample_interior(self, count: int, rng: Random | None = None) -> list[Point]:
        if count < 1:
            raise ValueError("count must be >= 1")
        rng = rng or Random(42)
        return [
            (rng.uniform(self.x_min, self.x_max), rng.uniform(self.y_min, self.y_max))
            for _ in range(count)
        ]
    # check overlapping with other cell, touching edges is allowed
    def overlaps(self, other: "CellRegion") -> bool:
        overlap_x = min(self.x_max, other.x_max) - max(self.x_min, other.x_min)
        overlap_y = min(self.y_max, other.y_max) - max(self.y_min, other.y_min)
        return overlap_x > 1e-12 and overlap_y > 1e-12

# define default cells     
DEFAULT_CELLS: tuple[CellRegion, ...] = (
    CellRegion(1, 23.0, 14.0, 57.0, 36.0),
    CellRegion(2, 63.0, 14.0, 97.0, 36.0),
    CellRegion(3, 23.0, 44.0, 57.0, 66.0),
    CellRegion(4, 63.0, 44.0, 97.0, 66.0),
)
    
# Cooling zones
class BoundarySide(str, Enum):
    BOTTOM = "bottom"
    TOP = "top"
    RIGHT = "right"
    LEFT = "left"
    
@dataclass(frozen=True)
class CoolingZone:
    zone_id: int
    side: BoundarySide
    start: Point
    end: Point
    normal: Point
    
    # validate zone values
    def __post_init__(self) -> None:
        if self.zone_id<1:
            raise ValueError("zone_id must be >= 1")
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        if (dx==0) and (dy==0):
            raise ValueError(f"Zone {self.zone_id}: start and end must differ.")
        if ((dx<0) and (dy==0)) or ((dx==0) and (dy<0)):
            raise ValueError(f"Zone {self.zone_id}: start > end is required")
        if abs(math.hypot(self.normal[0], self.normal[1]) - 1.0) > 1e-9:
            raise ValueError(f"Zone {self.zone_id}: normal vector should be a unit vector")
        if abs(self.normal[0]*dx + self.normal[1]*dy) > 1e-9:
            raise ValueError(f"Zone {self.zone_id}: normal must be perpendicular to the zone")

    @property
    def length(self)->float:
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        return math.hypot(dx, dy)
    
    @property
    def midpoint(self)-> Point:
        return (
            (self.end[0] + self.start[0]) / 2.0,
            (self.end[1] + self.start[1]) / 2.0
        )
    
    def sample(self, count: int, rng: Random | None = None) -> list[Point]:
        """Random points along the cooling segment for the boundary loss."""
        if count < 1:
            raise ValueError("count must be >= 1")

        rng = rng or Random(42)
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]

        return [
            (
                self.start[0] + rng.random() * dx,
                self.start[1] + rng.random() * dy,
            )
            for _ in range(count)
        ]

DEFAULT_COOLING_ZONES: tuple[CoolingZone, ...] = (
    CoolingZone(1, BoundarySide.BOTTOM, (20.0, 0.0), (100.0, 0.0), (0.0, -1.0)),
    CoolingZone(2, BoundarySide.RIGHT, (120.0, 10.0), (120.0, 70.0), (1.0, 0.0)),
    CoolingZone(3, BoundarySide.TOP, (20.0, 80.0), (100.0, 80.0), (0.0, 1.0)),
    CoolingZone(4, BoundarySide.LEFT, (0.0, 10.0), (0.0, 70.0), (-1.0, 0.0)),
)


# Sensor positions
@dataclass(frozen=True)
class Sensor:
    sensor_id: int
    x: float
    y: float

    def __post_init__(self) -> None:
        if self.sensor_id < 1:
            raise ValueError("sensor_id must be >= 1")
        if not math.isfinite(self.x) or not math.isfinite(self.y):
            raise ValueError(f"Sensor {self.sensor_id}: coordinates must be finite")

    @property
    def position(self) -> Point:
        return (self.x, self.y)

    @property
    def label(self) -> str:
        return f"S{self.sensor_id}"

    def distance_to(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)


DEFAULT_SENSORS: tuple[Sensor, ...] = (
    Sensor(1, 15.0, 20.0),
    Sensor(2, 45.0, 8.0),
    Sensor(3, 60.0, 29.0),
    Sensor(4, 105.0, 20.0),
    Sensor(5, 15.0, 58.0),
    Sensor(6, 60.0, 53.0),
    Sensor(7, 82.0, 72.0),
    Sensor(8, 106.0, 57.0),
)


# Module
@dataclass(frozen=True)
class ModuleGeometry:
    length_x: float = Lx
    length_y: float = Ly
    cells: tuple[CellRegion,...] = DEFAULT_CELLS
    cooling_zones: tuple[CoolingZone,...] = DEFAULT_COOLING_ZONES
    sensors: tuple[Sensor,...] = DEFAULT_SENSORS
    
    def __post_init__(self)-> None:
        if (self.length_x <=0) or (self.length_y <= 0): 
            raise ValueError("Module dimensions should be positive")
        cell_ids = [cell.cell_id for cell in self.cells]
        zone_ids = [zone.zone_id for zone in self.cooling_zones]
        sensor_ids = [sensor.sensor_id for sensor in self.sensors]
        if len(cell_ids) != len(set(cell_ids)):
            raise ValueError("Cell IDs must be unique")
        if len(zone_ids) != len(set(zone_ids)):
            raise ValueError("Zone IDs must be unique")
        if len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("Sensor IDs must be unique")
        for cell in self.cells:
            if (
                (cell.x_min<0)
                or (cell.y_min<0)
                or (cell.x_max>self.length_x)
                or (cell.y_max>self.length_y)
            ):
                raise ValueError(f"Cell {cell.cell_id} lies outside the module domain")
        for i, cell in enumerate(self.cells):
            for other in self.cells[i + 1:]:
                if cell.overlaps(other):
                    raise ValueError(
                        f"Cells {cell.cell_id} and {other.cell_id} overlap"
                    )
        for zone in self.cooling_zones:
            if (
                (zone.start[0]<0)
                or (zone.start[1]<0)
                or (zone.end[0]>self.length_x)
                or (zone.end[1]>self.length_y)
            ):
                raise ValueError(f"Zone {zone.zone_id} lies outside the module domain")
        for sensor in self.sensors:
            if (
                (sensor.x < 0)
                or (sensor.y < 0)
                or (sensor.x > self.length_x)
                or (sensor.y > self.length_y)
            ):
                raise ValueError(
                    f"Sensor {sensor.sensor_id} lies outside the module domain"
                )
            
        
    @property
    def area(self) -> float:
        return self.length_x * self.length_y
    
    @property
    def perimeter(self) -> float:
        return 2.0 * (self.length_x + self.length_y)
    
    @property
    def total_cooling_length(self) -> float:
        return sum(zone.length for zone in self.cooling_zones)
    
    
    def cell(self, cell_id: int)-> CellRegion:
        for cell in self.cells:
            if cell_id == cell.cell_id:
                return cell
        raise KeyError(f"Unknown cell_id: {cell_id}")
    
    # given (x,y), which cell contains it
    def cell_at(self, x: float, y: float) -> CellRegion | None:
        for cell in self.cells:
            if cell.contains(x, y):
                return cell
        return None

    def cooling_zone(self, zone_id: int)-> CoolingZone:
        for zone in self.cooling_zones:
            if zone.zone_id == zone_id:
                return zone
        raise KeyError(f"Unknown zone_id: {zone_id}")

    def sensor(self, sensor_id: int) -> Sensor:
        for sensor in self.sensors:
            if sensor.sensor_id == sensor_id:
                return sensor
        raise KeyError(f"Unknown sensor_id: {sensor_id}")

    @property
    def sensor_positions(self) -> tuple[Point, ...]:
        return tuple(sensor.position for sensor in self.sensors)
    
DEFAULT_GEOMETRY = ModuleGeometry()