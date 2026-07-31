from __future__ import annotations

from dataclasses import dataclass

from .config import SimulationConfig
from .contracts import SimulationCommand


Vector3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class ProductState:
    time_s: float
    position_m: Vector3
    velocity_m_s: Vector3


@dataclass(frozen=True, slots=True)
class ControlAction:
    velocity_m_s: Vector3
    actuator: str | None = None
    actuator_just_started: bool = False
    safe_stop: bool = False
    reason: str | None = None


class SortingController:
    def __init__(self, config: SimulationConfig, command: SimulationCommand) -> None:
        self.config = config
        self.command = command
        self._actuator_started_at_s: float | None = None

    def compute_action(self, state: ProductState) -> ControlAction:
        if not self.command.normal_routing_allowed:
            return ControlAction(
                velocity_m_s=(0.0, 0.0, 0.0),
                safe_stop=True,
                reason=self.command.safe_stop_reason,
            )

        if state.position_m[1] < self.config.sorter_position_m[1] - self.config.actuator.sorter_y_tolerance_m:
            return ControlAction(velocity_m_s=(0.0, self.config.conveyor_speed_m_s, 0.0))

        if self.command.expected_zone == "B":
            return ControlAction(velocity_m_s=(0.0, self.config.conveyor_speed_m_s, 0.0))

        if self.command.expected_zone in {"C", "D"}:
            return self._side_route_action(state)

        return ControlAction(velocity_m_s=(0.0, 0.0, 0.0), safe_stop=True, reason="unsupported_route")

    def _side_route_action(self, state: ProductState) -> ControlAction:
        just_started = False
        if self._actuator_started_at_s is None:
            self._actuator_started_at_s = state.time_s
            just_started = True

        elapsed_s = state.time_s - self._actuator_started_at_s
        if elapsed_s > self.config.actuator.max_activation_seconds:
            return ControlAction(velocity_m_s=(0.0, 0.0, 0.0), reason="actuator_activation_expired")

        direction = -1.0 if self.command.expected_zone == "C" else 1.0
        actuator = "C" if self.command.expected_zone == "C" else "D"
        return ControlAction(
            velocity_m_s=(
                direction * self.config.actuator.lateral_speed_m_s,
                self.config.actuator.post_sorter_forward_speed_m_s,
                0.0,
            ),
            actuator=actuator,
            actuator_just_started=just_started,
        )
