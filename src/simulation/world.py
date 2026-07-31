from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pybullet as p

from .config import SimulationConfig
from .contracts import InferenceResult, dimensions_for_inference, product_shape_for_object_id
from .controller import ControlAction


Vector3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class BodyState:
    position_m: Vector3
    velocity_m_s: Vector3


class SimulationWorld:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.client_id: int | None = None
        self.product_body_id: int | None = None
        self.product_dimensions_m: tuple[float, float, float] | None = None

    def __enter__(self) -> "SimulationWorld":
        self.connect()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def connect(self) -> None:
        if self.client_id is not None:
            return

        random.seed(self.config.seed)
        connection_mode = p.GUI if self.config.mode == "gui" else p.DIRECT
        self.client_id = p.connect(connection_mode)
        p.resetSimulation(physicsClientId=self.client_id)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client_id)
        p.setTimeStep(self.config.time_step_s, physicsClientId=self.client_id)
        p.setPhysicsEngineParameter(deterministicOverlappingPairs=1, physicsClientId=self.client_id)
        self._create_floor()
        self._create_conveyor()
        self._create_zones()
        self._create_actuators()

    def close(self) -> None:
        if self.client_id is not None and p.isConnected(self.client_id):
            p.disconnect(physicsClientId=self.client_id)
        self.client_id = None
        self.product_body_id = None

    def spawn_product(self, inference: InferenceResult) -> BodyState:
        self._require_client()
        dimensions = dimensions_for_inference(inference)
        shape = product_shape_for_object_id(inference.object_id)
        collision_shape, visual_shape = self._create_product_shapes(shape, dimensions)
        mass = self._product_mass(dimensions)
        height = dimensions[2]
        spawn = self.config.spawn_position_m
        position = (
            spawn[0],
            spawn[1],
            max(spawn[2], self.config.conveyor_top_z_m + height / 2.0),
        )
        self.product_body_id = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=position,
            baseOrientation=(0.0, 0.0, 0.0, 1.0),
            physicsClientId=self.client_id,
        )
        p.changeDynamics(
            self.product_body_id,
            -1,
            lateralFriction=0.6,
            spinningFriction=0.0,
            rollingFriction=0.0,
            linearDamping=0.0,
            angularDamping=1.0,
            physicsClientId=self.client_id,
        )
        self.product_dimensions_m = dimensions
        return self.read_product_state()

    def apply_action(self, action: ControlAction) -> BodyState:
        self._require_client()
        self._require_product()
        position, orientation = p.getBasePositionAndOrientation(self.product_body_id, physicsClientId=self.client_id)
        next_position = tuple(
            float(position[index]) + action.velocity_m_s[index] * self.config.time_step_s
            for index in range(3)
        )
        if self.product_dimensions_m is not None:
            next_position = (
                next_position[0],
                next_position[1],
                max(next_position[2], self.config.conveyor_top_z_m + self.product_dimensions_m[2] / 2.0),
            )
        p.resetBasePositionAndOrientation(
            self.product_body_id,
            next_position,
            orientation,
            physicsClientId=self.client_id,
        )
        p.resetBaseVelocity(
            self.product_body_id,
            linearVelocity=action.velocity_m_s,
            angularVelocity=(0.0, 0.0, 0.0),
            physicsClientId=self.client_id,
        )
        p.stepSimulation(physicsClientId=self.client_id)
        return self.read_product_state()

    def read_product_state(self) -> BodyState:
        self._require_client()
        self._require_product()
        position, _orientation = p.getBasePositionAndOrientation(self.product_body_id, physicsClientId=self.client_id)
        velocity, _angular_velocity = p.getBaseVelocity(self.product_body_id, physicsClientId=self.client_id)
        return BodyState(
            position_m=(float(position[0]), float(position[1]), float(position[2])),
            velocity_m_s=(float(velocity[0]), float(velocity[1]), float(velocity[2])),
        )

    def detect_zone(self, position_m: Vector3) -> str | None:
        for zone, target in self.config.zone_positions_m.items():
            distance = math.dist(position_m[:2], target[:2])
            if distance <= self.config.zone_radius_m:
                return zone
        return None

    def _create_floor(self) -> None:
        self._require_client()
        half_x = self.config.world_size_m[0] / 2.0
        half_y = self.config.world_size_m[1] / 2.0
        collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=(half_x, half_y, 0.02),
            physicsClientId=self.client_id,
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=(half_x, half_y, 0.02),
            rgbaColor=(0.78, 0.78, 0.78, 1.0),
            physicsClientId=self.client_id,
        )
        p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=(0.0, 0.0, -0.02),
            physicsClientId=self.client_id,
        )

    def _create_conveyor(self) -> None:
        self._require_client()
        half_extents = (
            self.config.conveyor_width_m / 2.0,
            self.config.conveyor_length_m / 2.0,
            0.025,
        )
        collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.client_id,
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=(0.22, 0.24, 0.26, 1.0),
            physicsClientId=self.client_id,
        )
        p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=(0.0, 0.0, self.config.conveyor_top_z_m - 0.025),
            physicsClientId=self.client_id,
        )

    def _create_zones(self) -> None:
        self._require_client()
        for zone, position in self.config.zone_positions_m.items():
            color = {
                "B": (0.1, 0.55, 0.24, 0.35),
                "C": (0.87, 0.45, 0.1, 0.35),
                "D": (0.18, 0.36, 0.78, 0.35),
            }[zone]
            visual = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=self.config.zone_radius_m,
                length=0.03,
                rgbaColor=color,
                physicsClientId=self.client_id,
            )
            p.createMultiBody(
                baseMass=0.0,
                baseVisualShapeIndex=visual,
                basePosition=(position[0], position[1], self.config.conveyor_top_z_m + 0.02),
                physicsClientId=self.client_id,
            )

    def _create_actuators(self) -> None:
        self._require_client()
        for x, color in [(-0.72, (0.87, 0.45, 0.1, 1.0)), (0.72, (0.18, 0.36, 0.78, 1.0))]:
            visual = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=(0.06, 0.22, 0.12),
                rgbaColor=color,
                physicsClientId=self.client_id,
            )
            p.createMultiBody(
                baseMass=0.0,
                baseVisualShapeIndex=visual,
                basePosition=(x, self.config.sorter_position_m[1], self.config.conveyor_top_z_m + 0.12),
                physicsClientId=self.client_id,
            )

    def _create_product_shapes(
        self,
        shape: str,
        dimensions: tuple[float, float, float],
    ) -> tuple[int, int]:
        self._require_client()
        if shape == "cylinder":
            radius = max(dimensions[0], dimensions[1]) / 2.0
            height = dimensions[2]
            collision = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=radius,
                height=height,
                physicsClientId=self.client_id,
            )
            visual = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=radius,
                length=height,
                rgbaColor=(0.82, 0.2, 0.18, 1.0),
                physicsClientId=self.client_id,
            )
            return collision, visual

        half_extents = (dimensions[0] / 2.0, dimensions[1] / 2.0, dimensions[2] / 2.0)
        color = (0.76, 0.58, 0.32, 1.0) if shape != "elongated_box" else (0.2, 0.5, 0.64, 1.0)
        collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.client_id,
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=color,
            physicsClientId=self.client_id,
        )
        return collision, visual

    def _product_mass(self, dimensions: tuple[float, float, float]) -> float:
        volume = dimensions[0] * dimensions[1] * dimensions[2]
        return max(0.15, min(3.0, volume * 160.0))

    def _require_client(self) -> None:
        if self.client_id is None:
            raise RuntimeError("PyBullet client is not connected")

    def _require_product(self) -> None:
        if self.product_body_id is None:
            raise RuntimeError("Product is not spawned")
