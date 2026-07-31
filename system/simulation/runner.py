from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .config import SimulationConfig
from .contracts import (
    InferenceResult,
    SimulationCommand,
    SimulationEvent,
    SimulationInputError,
    SimulationResult,
    TrajectoryPoint,
    dimensions_for_inference,
)
from .controller import ProductState, SortingController
from .logging import write_simulation_artifacts
from .world import BodyState, SimulationWorld


def run_simulation(
    *,
    inference: InferenceResult,
    config: SimulationConfig,
    output_dir: Path,
    save_events: bool = True,
    save_trajectory: bool = True,
) -> SimulationResult:
    events: list[SimulationEvent] = []
    trajectory: list[TrajectoryPoint] = []

    try:
        command = SimulationCommand.from_inference(inference, config.confidence_threshold)
    except SimulationInputError as exc:
        result = _build_result(
            status="error",
            success=False,
            inference=inference,
            final_zone=None,
            final_position_m=config.spawn_position_m,
            duration_s=0.0,
            steps=0,
            error=str(exc),
        )
        events.append(_event(0.0, "error", inference, {"error": str(exc)}))
        debug = _debug_payload(config, None, events, trajectory)
        return write_simulation_artifacts(
            output_dir=output_dir,
            inference=inference,
            result=result,
            events=events,
            trajectory=trajectory,
            save_events=save_events,
            save_trajectory=save_trajectory,
            debug=debug,
        )

    final_state: BodyState | None = None
    final_zone: str | None = None
    result: SimulationResult | None = None

    with SimulationWorld(config) as world:
        final_state = world.spawn_product(inference)
        events.append(
            _event(
                0.0,
                "spawn",
                inference,
                {"dimensions_m": dimensions_for_inference(inference), "backend": world.backend_name},
            )
        )
        trajectory.append(_trajectory(0.0, final_state, world.detect_zone(final_state.position_m)))

        if not command.normal_routing_allowed:
            controller = SortingController(config, command)
            action = controller.compute_action(
                ProductState(time_s=0.0, position_m=final_state.position_m, velocity_m_s=final_state.velocity_m_s)
            )
            final_state = world.apply_action(action)
            duration_s = config.time_step_s
            trajectory.append(_trajectory(duration_s, final_state, world.detect_zone(final_state.position_m)))
            events.append(_event(duration_s, "safe_stop", inference, {"reason": command.safe_stop_reason}))
            result = _build_result(
                status="safe_stop",
                success=False,
                inference=inference,
                final_zone=None,
                final_position_m=final_state.position_m,
                duration_s=duration_s,
                steps=1,
                error=command.safe_stop_reason,
            )
        else:
            result, final_state, final_zone = _run_normal_route(
                inference=inference,
                command=command,
                config=config,
                world=world,
                events=events,
                trajectory=trajectory,
                initial_state=final_state,
            )

        if config.mode == "gui" and config.gui_linger_seconds > 0.0:
            # Даем оператору увидеть финальное положение объекта перед закрытием PyBullet-окна.
            time.sleep(config.gui_linger_seconds)

    if result is None or final_state is None:
        result = _build_result(
            status="error",
            success=False,
            inference=inference,
            final_zone=final_zone,
            final_position_m=config.spawn_position_m,
            duration_s=0.0,
            steps=0,
            error="simulation_finished_without_result",
        )

    debug = _debug_payload(config, command, events, trajectory)
    return write_simulation_artifacts(
        output_dir=output_dir,
        inference=inference,
        result=result,
        events=events,
        trajectory=trajectory,
        save_events=save_events,
        save_trajectory=save_trajectory,
        debug=debug,
    )


def _run_normal_route(
    *,
    inference: InferenceResult,
    command: SimulationCommand,
    config: SimulationConfig,
    world: SimulationWorld,
    events: list[SimulationEvent],
    trajectory: list[TrajectoryPoint],
    initial_state: BodyState,
) -> tuple[SimulationResult, BodyState, str | None]:
    controller = SortingController(config, command)
    state = initial_state
    camera_seen = False
    sorter_seen = False
    actuator_events: set[str] = set()
    zone_entered: str | None = None

    for step in range(1, config.max_steps + 1):
        before_time_s = (step - 1) * config.time_step_s
        action = controller.compute_action(
            ProductState(time_s=before_time_s, position_m=state.position_m, velocity_m_s=state.velocity_m_s)
        )
        if action.actuator_just_started and action.actuator is not None and action.actuator not in actuator_events:
            actuator_events.add(action.actuator)
            events.append(_event(before_time_s, f"actuator_{action.actuator.lower()}_on", inference, {}))

        state = world.apply_action(action)
        if config.mode == "gui" and config.realtime:
            # В GUI-режиме шаги замедляются до реального времени, чтобы маршрут был виден глазами.
            time.sleep(config.time_step_s)
        time_s = step * config.time_step_s
        zone_hint = world.detect_zone(state.position_m)
        trajectory.append(_trajectory(time_s, state, zone_hint))

        if not camera_seen and state.position_m[1] >= config.camera_zone_position_m[1]:
            camera_seen = True
            events.append(_event(time_s, "camera_zone", inference, {}))

        if not sorter_seen and state.position_m[1] >= config.sorter_position_m[1]:
            sorter_seen = True
            events.append(_event(time_s, "sorter_reached", inference, {}))

        if zone_hint is not None:
            zone_entered = zone_hint
            events.append(_event(time_s, "zone_entered", inference, {"zone": zone_hint}))
            if zone_hint == command.expected_zone:
                events.append(_event(time_s, "completed", inference, {"zone": zone_hint}))
                return (
                    _build_result(
                        status="completed",
                        success=True,
                        inference=inference,
                        final_zone=zone_hint,
                        final_position_m=state.position_m,
                        duration_s=time_s,
                        steps=step,
                        error=None,
                    ),
                    state,
                    zone_entered,
                )

            events.append(_event(time_s, "error", inference, {"expected_zone": command.expected_zone, "actual_zone": zone_hint}))
            return (
                _build_result(
                    status="error",
                    success=False,
                    inference=inference,
                    final_zone=zone_hint,
                    final_position_m=state.position_m,
                    duration_s=time_s,
                    steps=step,
                    error=f"entered_wrong_zone: expected {command.expected_zone}, got {zone_hint}",
                ),
                state,
                zone_entered,
            )

    duration_s = config.max_steps * config.time_step_s
    events.append(_event(duration_s, "timeout", inference, {"expected_zone": command.expected_zone}))
    return (
        _build_result(
            status="timeout",
            success=False,
            inference=inference,
            final_zone=zone_entered,
            final_position_m=state.position_m,
            duration_s=duration_s,
            steps=config.max_steps,
            error="simulation_timeout",
        ),
        state,
        zone_entered,
    )


def _build_result(
    *,
    status: str,
    success: bool,
    inference: InferenceResult,
    final_zone: str | None,
    final_position_m: tuple[float, float, float],
    duration_s: float,
    steps: int,
    error: str | None,
) -> SimulationResult:
    return SimulationResult(
        status=status,
        success=success,
        object_id=inference.object_id,
        class_id=inference.class_id,
        target_zone=inference.target_zone,
        command=inference.command,
        final_zone=final_zone,
        final_position_m=final_position_m,
        duration_s=duration_s,
        steps=steps,
        events_file=None,
        trajectory_file=None,
        error=error,
    )


def _event(time_s: float, event: str, inference: InferenceResult, details: dict[str, Any]) -> SimulationEvent:
    return SimulationEvent(
        time_s=time_s,
        event=event,
        object_id=inference.object_id,
        command=inference.command,
        target_zone=inference.target_zone,
        details=details,
    )


def _trajectory(time_s: float, state: BodyState, zone_hint: str | None) -> TrajectoryPoint:
    return TrajectoryPoint(
        time_s=time_s,
        position_m=state.position_m,
        velocity_m_s=state.velocity_m_s,
        zone_hint=zone_hint,
    )


def _debug_payload(
    config: SimulationConfig,
    command: SimulationCommand | None,
    events: list[SimulationEvent],
    trajectory: list[TrajectoryPoint],
) -> dict[str, Any]:
    return {
        "config": {
            "mode": config.mode,
            "seed": config.seed,
            "time_step_s": config.time_step_s,
            "max_seconds": config.max_seconds,
            "conveyor_speed_m_s": config.conveyor_speed_m_s,
            "zone_radius_m": config.zone_radius_m,
            "confidence_threshold": config.confidence_threshold,
            "realtime": config.realtime,
            "gui_linger_seconds": config.gui_linger_seconds,
        },
        "command": command.to_dict() if command is not None else None,
        "events_count": len(events),
        "trajectory_points": len(trajectory),
    }
