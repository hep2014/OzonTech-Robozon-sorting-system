from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


Vector3 = tuple[float, float, float]
SimulationMode = Literal["direct", "gui"]


@dataclass(frozen=True, slots=True)
class ActuatorConfig:
    sorter_y_tolerance_m: float = 0.02
    lateral_speed_m_s: float = 1.2
    post_sorter_forward_speed_m_s: float = 0.2
    max_activation_seconds: float = 3.0


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    world_size_m: tuple[float, float] = (6.0, 10.0)
    conveyor_width_m: float = 1.0
    conveyor_length_m: float = 8.0
    conveyor_top_z_m: float = 0.8
    spawn_position_m: Vector3 = (0.0, -3.5, 0.9)
    camera_zone_position_m: Vector3 = (0.0, -1.2, 0.9)
    sorter_position_m: Vector3 = (0.0, 1.2, 0.9)
    zone_positions_m: dict[str, Vector3] = field(
        default_factory=lambda: {
            "B": (0.0, 4.2, 0.9),
            "C": (-2.3, 1.8, 0.9),
            "D": (2.3, 1.8, 0.9),
        }
    )
    conveyor_speed_m_s: float = 0.8
    time_step_s: float = 1.0 / 240.0
    max_seconds: float = 10.0
    zone_radius_m: float = 0.45
    confidence_threshold: float = 0.5
    mode: SimulationMode = "gui"
    realtime: bool = True
    gui_linger_seconds: float = 2.0
    seed: int = 42
    actuator: ActuatorConfig = field(default_factory=ActuatorConfig)

    @property
    def max_steps(self) -> int:
        return max(1, int(round(self.max_seconds / self.time_step_s)))
