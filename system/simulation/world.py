from __future__ import annotations

import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

try:
    import pybullet as p
except ModuleNotFoundError:  # pragma: no cover - зависит от локальных нативных wheel-пакетов.
    p = None

from .config import SimulationConfig
from .contracts import InferenceResult, dimensions_for_inference, product_shape_for_inference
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
        self.backend_name: str = "unconnected"
        self._kinematic_state: BodyState | None = None
        self._textures: dict[str, int] = {}

    def __enter__(self) -> "SimulationWorld":
        self.connect()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def connect(self) -> None:
        if self.client_id is not None:
            return

        random.seed(self.config.seed)
        if p is None:
            if self.config.mode == "gui":
                raise RuntimeError(
                    "PyBullet не установлен. Для пользовательской GUI-анимации установите `pybullet` "
                    "в текущую Python-среду."
                )
            self.client_id = -1
            self.backend_name = "kinematic"
            return

        connection_mode = p.GUI if self.config.mode == "gui" else p.DIRECT
        self.client_id = p.connect(connection_mode)
        self.backend_name = "pybullet"
        p.resetSimulation(physicsClientId=self.client_id)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client_id)
        p.setTimeStep(self.config.time_step_s, physicsClientId=self.client_id)
        p.setPhysicsEngineParameter(deterministicOverlappingPairs=1, physicsClientId=self.client_id)
        self._configure_view()
        self._create_floor()
        self._create_conveyor()
        self._create_zones()
        self._create_actuators()

    def close(self) -> None:
        if self.backend_name == "pybullet" and self.client_id is not None and p is not None and p.isConnected(self.client_id):
            p.disconnect(physicsClientId=self.client_id)
        self.client_id = None
        self.product_body_id = None
        self.product_dimensions_m = None
        self.backend_name = "unconnected"
        self._kinematic_state = None

    def spawn_product(self, inference: InferenceResult) -> BodyState:
        self._require_client()
        dimensions = dimensions_for_inference(inference)
        if self.backend_name == "kinematic":
            height = dimensions[2]
            spawn = self.config.spawn_position_m
            position = (
                spawn[0],
                spawn[1],
                max(spawn[2], self.config.conveyor_top_z_m + height / 2.0),
            )
            self.product_dimensions_m = dimensions
            self._kinematic_state = BodyState(position_m=position, velocity_m_s=(0.0, 0.0, 0.0))
            return self._kinematic_state

        assert p is not None
        shape = product_shape_for_inference(inference)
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
        texture_name = "plastic_red" if shape == "cylinder" else "blue_composite" if shape == "elongated_box" else "cardboard"
        self._apply_texture(self.product_body_id, texture_name, specular=(0.2, 0.2, 0.22))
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
        if self.backend_name == "kinematic":
            assert self._kinematic_state is not None
            position = self._kinematic_state.position_m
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
            self._kinematic_state = BodyState(position_m=next_position, velocity_m_s=action.velocity_m_s)
            return self._kinematic_state

        assert p is not None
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
        if self.backend_name == "kinematic":
            assert self._kinematic_state is not None
            return self._kinematic_state

        assert p is not None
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

    def _configure_view(self) -> None:
        """Настроить PyBullet GUI ближе к презентационной Blender-сцене."""

        self._require_client()
        assert p is not None
        try:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client_id)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, physicsClientId=self.client_id)
            p.resetDebugVisualizerCamera(
                cameraDistance=6.2,
                cameraYaw=36.0,
                cameraPitch=-48.0,
                cameraTargetPosition=(0.0, 0.55, 0.55),
                physicsClientId=self.client_id,
            )
        except Exception:
            # DIRECT-режим и некоторые GPU-драйверы могут не поддерживать отдельные GUI-флаги.
            return

    def _create_visual_box(
        self,
        *,
        position: Vector3,
        half_extents: Vector3,
        color: tuple[float, float, float, float],
        texture_name: str | None = None,
        orientation: tuple[float, float, float, float] | None = None,
        specular: tuple[float, float, float] = (0.35, 0.35, 0.35),
    ) -> int:
        """Создать декоративный box без collision, чтобы визуал не мешал маршрутизации."""

        self._require_client()
        assert p is not None
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=color,
            physicsClientId=self.client_id,
        )
        body = p.createMultiBody(
            baseMass=0.0,
            baseVisualShapeIndex=visual,
            basePosition=position,
            baseOrientation=orientation or (0.0, 0.0, 0.0, 1.0),
            physicsClientId=self.client_id,
        )
        if texture_name is not None:
            self._apply_texture(body, texture_name, specular=specular)
        return int(body)

    def _create_visual_cylinder(
        self,
        *,
        position: Vector3,
        radius: float,
        length: float,
        color: tuple[float, float, float, float],
        texture_name: str | None = None,
        orientation: tuple[float, float, float, float] | None = None,
    ) -> int:
        """Создать декоративный цилиндр для роликов, маяков и подсветки зон."""

        self._require_client()
        assert p is not None
        visual = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=radius,
            length=length,
            rgbaColor=color,
            physicsClientId=self.client_id,
        )
        body = p.createMultiBody(
            baseMass=0.0,
            baseVisualShapeIndex=visual,
            basePosition=position,
            baseOrientation=orientation or (0.0, 0.0, 0.0, 1.0),
            physicsClientId=self.client_id,
        )
        if texture_name is not None:
            self._apply_texture(body, texture_name)
        return int(body)

    def _create_floor(self) -> None:
        self._require_client()
        assert p is not None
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
            rgbaColor=(0.84, 0.87, 0.91, 1.0),
            physicsClientId=self.client_id,
        )
        floor = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=(0.0, 0.0, -0.02),
            physicsClientId=self.client_id,
        )
        self._apply_texture(floor, "floor_grid", specular=(0.18, 0.18, 0.18))

    def _create_conveyor(self) -> None:
        self._require_client()
        assert p is not None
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
            rgbaColor=(0.12, 0.14, 0.18, 1.0),
            physicsClientId=self.client_id,
        )
        belt = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=(0.0, 0.0, self.config.conveyor_top_z_m - 0.025),
            physicsClientId=self.client_id,
        )
        self._apply_texture(belt, "conveyor_rubber", specular=(0.06, 0.06, 0.08))

        rail_z = self.config.conveyor_top_z_m + 0.08
        for x in (-self.config.conveyor_width_m / 2.0 - 0.06, self.config.conveyor_width_m / 2.0 + 0.06):
            self._create_visual_box(
                position=(x, 0.0, rail_z),
                half_extents=(0.035, self.config.conveyor_length_m / 2.0, 0.045),
                color=(0.58, 0.63, 0.68, 1.0),
                texture_name="brushed_metal",
            )

        roller_orientation = p.getQuaternionFromEuler((0.0, math.pi / 2.0, 0.0))
        for y in [value * 0.8 for value in range(-5, 6)]:
            self._create_visual_cylinder(
                position=(0.0, y, self.config.conveyor_top_z_m - 0.01),
                radius=0.025,
                length=self.config.conveyor_width_m + 0.08,
                color=(0.33, 0.36, 0.39, 1.0),
                texture_name="brushed_metal",
                orientation=roller_orientation,
            )

    def _create_zones(self) -> None:
        self._require_client()
        assert p is not None
        for zone, position in self.config.zone_positions_m.items():
            color = {
                "B": (0.08, 0.64, 0.42, 0.72),
                "C": (1.0, 0.48, 0.08, 0.72),
                "D": (0.18, 0.36, 0.92, 0.72),
            }[zone]
            self._create_visual_cylinder(
                position=(position[0], position[1], self.config.conveyor_top_z_m + 0.018),
                radius=self.config.zone_radius_m,
                length=0.026,
                color=color,
                texture_name="zone_target",
            )

            tray_color = (color[0], color[1], color[2], 0.95)
            self._create_visual_box(
                position=(position[0], position[1] + 0.34, self.config.conveyor_top_z_m + 0.14),
                half_extents=(0.55, 0.035, 0.12),
                color=tray_color,
                texture_name="brushed_metal",
            )
            self._create_visual_box(
                position=(position[0] - 0.55, position[1], self.config.conveyor_top_z_m + 0.14),
                half_extents=(0.035, 0.34, 0.12),
                color=tray_color,
                texture_name="brushed_metal",
            )
            self._create_visual_box(
                position=(position[0] + 0.55, position[1], self.config.conveyor_top_z_m + 0.14),
                half_extents=(0.035, 0.34, 0.12),
                color=tray_color,
                texture_name="brushed_metal",
            )
            p.addUserDebugText(
                zone,
                textPosition=(position[0] - 0.08, position[1] - 0.05, self.config.conveyor_top_z_m + 0.28),
                textColorRGB=(1.0, 1.0, 1.0),
                textSize=1.25,
                lifeTime=0,
                physicsClientId=self.client_id,
            )

    def _create_actuators(self) -> None:
        self._require_client()
        assert p is not None

        camera_y = self.config.camera_zone_position_m[1]
        scanner_color = (0.0, 0.42, 1.0, 0.82)
        self._create_visual_box(
            position=(-0.66, camera_y, self.config.conveyor_top_z_m + 0.55),
            half_extents=(0.035, 0.035, 0.48),
            color=(0.22, 0.25, 0.29, 1.0),
            texture_name="brushed_metal",
        )
        self._create_visual_box(
            position=(0.66, camera_y, self.config.conveyor_top_z_m + 0.55),
            half_extents=(0.035, 0.035, 0.48),
            color=(0.22, 0.25, 0.29, 1.0),
            texture_name="brushed_metal",
        )
        self._create_visual_box(
            position=(0.0, camera_y, self.config.conveyor_top_z_m + 1.02),
            half_extents=(0.72, 0.035, 0.035),
            color=(0.22, 0.25, 0.29, 1.0),
            texture_name="brushed_metal",
        )
        self._create_visual_box(
            position=(0.0, camera_y, self.config.conveyor_top_z_m + 0.52),
            half_extents=(0.48, 0.012, 0.18),
            color=(0.0, 0.62, 1.0, 0.22),
        )
        self._create_visual_cylinder(
            position=(0.0, camera_y, self.config.conveyor_top_z_m + 1.08),
            radius=0.06,
            length=0.04,
            color=scanner_color,
        )

        sorter_y = self.config.sorter_position_m[1]
        self._create_visual_box(
            position=(0.0, sorter_y - 0.08, self.config.conveyor_top_z_m + 0.38),
            half_extents=(0.68, 0.035, 0.035),
            color=(0.22, 0.25, 0.29, 1.0),
            texture_name="brushed_metal",
        )
        for x, zone, color in [
            (-0.72, "C", (1.0, 0.48, 0.08, 1.0)),
            (0.72, "D", (0.18, 0.36, 0.92, 1.0)),
        ]:
            self._create_visual_box(
                position=(x, sorter_y, self.config.conveyor_top_z_m + 0.14),
                half_extents=(0.06, 0.24, 0.14),
                color=color,
                texture_name="brushed_metal",
            )
            paddle_angle = -0.32 if zone == "C" else 0.32
            self._create_visual_box(
                position=(x * 0.55, sorter_y + 0.12, self.config.conveyor_top_z_m + 0.09),
                half_extents=(0.035, 0.38, 0.09),
                color=(color[0], color[1], color[2], 0.92),
                orientation=p.getQuaternionFromEuler((0.0, 0.0, paddle_angle)),
                texture_name="brushed_metal",
            )
            p.addUserDebugText(
                zone,
                textPosition=(x - 0.04, sorter_y - 0.04, self.config.conveyor_top_z_m + 0.34),
                textColorRGB=(1.0, 1.0, 1.0),
                textSize=0.8,
                lifeTime=0,
                physicsClientId=self.client_id,
            )

    def _create_product_shapes(
        self,
        shape: str,
        dimensions: tuple[float, float, float],
    ) -> tuple[int, int]:
        self._require_client()
        assert p is not None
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

    def _apply_texture(
        self,
        body_id: int,
        texture_name: str,
        *,
        specular: tuple[float, float, float] = (0.28, 0.28, 0.28),
    ) -> None:
        """Назначить процедурную PNG-текстуру телу, если PyBullet смог ее загрузить."""

        self._require_client()
        assert p is not None
        texture_id = self._texture(texture_name)
        if texture_id is None:
            return
        try:
            p.changeVisualShape(
                body_id,
                -1,
                textureUniqueId=texture_id,
                specularColor=specular,
                physicsClientId=self.client_id,
            )
        except Exception:
            # Текстура - декоративная часть сцены; физика и маршрут не должны от нее зависеть.
            return

    def _texture(self, texture_name: str) -> int | None:
        """Загрузить текстуру один раз на мир симуляции."""

        self._require_client()
        assert p is not None
        if texture_name in self._textures:
            return self._textures[texture_name]

        texture_file = _ensure_texture_file(texture_name)
        try:
            texture_id = int(p.loadTexture(str(texture_file), physicsClientId=self.client_id))
        except Exception:
            return None

        self._textures[texture_name] = texture_id
        return texture_id

    def _require_client(self) -> None:
        if self.client_id is None:
            raise RuntimeError("PyBullet client is not connected")

    def _require_product(self) -> None:
        if self.backend_name == "kinematic":
            if self._kinematic_state is None:
                raise RuntimeError("Product is not spawned")
            return
        if self.product_body_id is None:
            raise RuntimeError("Product is not spawned")


def _ensure_texture_file(texture_name: str) -> Path:
    """Создать процедурную текстуру во временном кеше и вернуть путь к PNG."""

    texture_dir = Path(tempfile.gettempdir()) / "sorting_system_textures"
    texture_dir.mkdir(parents=True, exist_ok=True)
    texture_file = texture_dir / f"{texture_name}.png"
    if texture_file.exists():
        return texture_file

    painters = {
        "floor_grid": _paint_floor_grid,
        "conveyor_rubber": _paint_conveyor_rubber,
        "brushed_metal": _paint_brushed_metal,
        "cardboard": _paint_cardboard,
        "plastic_red": _paint_plastic_red,
        "blue_composite": _paint_blue_composite,
        "zone_target": _paint_zone_target,
    }
    painter = painters.get(texture_name, _paint_floor_grid)
    painter(texture_file)
    return texture_file


def _paint_floor_grid(path: Path) -> None:
    """Нарисовать светлый индустриальный пол с мягкой сеткой."""

    image = Image.new("RGB", (256, 256), (210, 216, 224))
    draw = ImageDraw.Draw(image)
    for value in range(0, 256, 32):
        draw.line((value, 0, value, 256), fill=(188, 197, 208), width=2)
        draw.line((0, value, 256, value), fill=(188, 197, 208), width=2)
    _add_texture_noise(image, seed=11, strength=13)
    image.save(path)


def _paint_conveyor_rubber(path: Path) -> None:
    """Нарисовать темную резину конвейера с поперечными ребрами."""

    image = Image.new("RGB", (256, 256), (31, 35, 43))
    draw = ImageDraw.Draw(image)
    for value in range(-256, 512, 28):
        draw.line((value, 0, value + 128, 256), fill=(48, 54, 65), width=7)
        draw.line((value + 12, 0, value + 140, 256), fill=(21, 24, 30), width=2)
    _add_texture_noise(image, seed=23, strength=9)
    image.save(path)


def _paint_brushed_metal(path: Path) -> None:
    """Нарисовать серый металл с горизонтальной щеткой."""

    image = Image.new("RGB", (256, 256), (126, 134, 143))
    draw = ImageDraw.Draw(image)
    rng = random.Random(31)
    for y in range(256):
        shade = 118 + rng.randint(-12, 18)
        draw.line((0, y, 256, y), fill=(shade, shade + 5, shade + 10))
    for value in range(0, 256, 64):
        draw.line((value, 0, value, 256), fill=(156, 164, 174), width=2)
    image.save(path)


def _paint_cardboard(path: Path) -> None:
    """Нарисовать картонную поверхность для коробок."""

    image = Image.new("RGB", (256, 256), (184, 139, 84))
    draw = ImageDraw.Draw(image)
    for value in range(0, 256, 48):
        draw.line((value, 0, value + 80, 256), fill=(154, 113, 68), width=3)
    draw.rectangle((103, 0, 111, 256), fill=(128, 92, 56))
    draw.rectangle((0, 121, 256, 129), fill=(128, 92, 56))
    _add_texture_noise(image, seed=47, strength=18)
    image.save(path)


def _paint_plastic_red(path: Path) -> None:
    """Нарисовать глянцевый красный пластик для бутылок и цилиндров."""

    image = Image.new("RGB", (256, 256), (198, 42, 38))
    draw = ImageDraw.Draw(image)
    for x in range(256):
        highlight = int(42 * math.exp(-((x - 78) ** 2) / 900.0))
        draw.line((x, 0, x, 256), fill=(min(255, 198 + highlight), min(255, 42 + highlight), min(255, 38 + highlight)))
    _add_texture_noise(image, seed=59, strength=8)
    image.save(path)


def _paint_blue_composite(path: Path) -> None:
    """Нарисовать синюю композитную поверхность для вытянутых объектов."""

    image = Image.new("RGB", (256, 256), (39, 113, 154))
    draw = ImageDraw.Draw(image)
    for value in range(0, 256, 18):
        draw.line((0, value, 256, value + 42), fill=(61, 149, 192), width=3)
    _add_texture_noise(image, seed=67, strength=12)
    image.save(path)


def _paint_zone_target(path: Path) -> None:
    """Нарисовать концентрическую мишень, чтобы зоны были хорошо читаемы сверху."""

    image = Image.new("RGB", (256, 256), (240, 246, 255))
    draw = ImageDraw.Draw(image)
    for radius, color in [(120, (41, 98, 255)), (86, (255, 255, 255)), (54, (116, 61, 245)), (24, (255, 255, 255))]:
        draw.ellipse((128 - radius, 128 - radius, 128 + radius, 128 + radius), fill=color)
    _add_texture_noise(image, seed=79, strength=6)
    image.save(path)


def _add_texture_noise(image: Image.Image, *, seed: int, strength: int) -> None:
    """Добавить легкую зернистость, чтобы материалы не выглядели плоскими."""

    rng = random.Random(seed)
    pixels = image.load()
    width, height = image.size
    for y in range(height):
        for x in range(width):
            delta = rng.randint(-strength, strength)
            red, green, blue = pixels[x, y]
            pixels[x, y] = (
                max(0, min(255, red + delta)),
                max(0, min(255, green + delta)),
                max(0, min(255, blue + delta)),
            )
