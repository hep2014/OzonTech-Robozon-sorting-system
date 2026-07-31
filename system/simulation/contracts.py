from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


SimulationStatus = Literal["completed", "timeout", "safe_stop", "error"]
SUPPORTED_ROUTING_COMMANDS = {
    "route_to_zone_b": "B",
    "route_to_zone_c": "C",
    "route_to_zone_d": "D",
}
VALID_ZONES = {"B", "C", "D"}
DEFAULT_DIMENSIONS_M = (0.3, 0.2, 0.2)
OBJECT_DIMENSIONS_M = {
    "бутылка": (0.08, 0.08, 0.3),
    "bottle": (0.08, 0.08, 0.3),
    "цилиндр": (0.18, 0.18, 0.28),
    "cylinder": (0.18, 0.18, 0.28),
    "тарелка": (0.28, 0.28, 0.05),
    "plate": (0.28, 0.28, 0.05),
    "ручка": (0.04, 0.35, 0.04),
    "pen": (0.04, 0.35, 0.04),
    "мешок": (0.35, 0.24, 0.18),
    "bag": (0.35, 0.24, 0.18),
    "пуфик": (0.42, 0.42, 0.28),
    "pouf": (0.42, 0.42, 0.28),
    "моющее_средство": (0.18, 0.12, 0.28),
    "detergent": (0.18, 0.12, 0.28),
    "шлем": (0.28, 0.22, 0.18),
    "helmet": (0.28, 0.22, 0.18),
    "ланчбокс": (0.25, 0.18, 0.1),
    "lunchbox": (0.25, 0.18, 0.1),
    "короб_300х200х200": (0.3, 0.2, 0.2),
    "короб_400х400х300": (0.4, 0.4, 0.3),
    "box": (0.3, 0.2, 0.2),
}
CYLINDER_OBJECT_HINTS = {
    "бутылка",
    "bottle",
    "цилиндр",
    "cylinder",
    "тарелка",
    "plate",
}
ELONGATED_OBJECT_HINTS = {"ручка", "pen"}


class SimulationInputError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class InferenceResult:
    object_id: str
    class_id: str | None
    target_zone: str | None
    command: str
    status: str
    bbox: tuple[int, int, int, int] | None
    confidence: float | None
    dimensions_m: tuple[float, float, float] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InferenceResult":
        if not isinstance(data, dict):
            raise SimulationInputError("Inference JSON must contain an object")

        for field_name in ["object_id", "class_id", "target_zone", "command", "status", "bbox", "confidence"]:
            if field_name not in data:
                raise SimulationInputError(f"Missing required field: {field_name}")

        object_id = _parse_optional_string(data["object_id"], "object_id")
        if object_id is None or object_id == "":
            raise SimulationInputError("object_id must be a non-empty string")

        command = _parse_required_string(data["command"], "command")
        status = _parse_required_string(data["status"], "status")
        class_id = _parse_optional_string(data["class_id"], "class_id")
        target_zone = _parse_optional_string(data["target_zone"], "target_zone")
        bbox = _parse_bbox(data["bbox"])
        confidence = _parse_confidence(data["confidence"])
        dimensions_m = _parse_dimensions_mm(data.get("dimensions_mm"))

        return cls(
            object_id=object_id,
            class_id=class_id,
            target_zone=target_zone,
            command=command,
            status=status,
            bbox=bbox,
            confidence=confidence,
            dimensions_m=dimensions_m,
            raw=dict(data),
        )

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.raw)
        data.update(
            {
                "object_id": self.object_id,
                "class_id": self.class_id,
                "target_zone": self.target_zone,
                "command": self.command,
                "status": self.status,
                "bbox": list(self.bbox) if self.bbox is not None else None,
                "confidence": self.confidence,
            }
        )
        if self.dimensions_m is not None:
            data["dimensions_mm"] = [value * 1000.0 for value in self.dimensions_m]
        return _json_ready(data)

    @property
    def normalized_object_id(self) -> str:
        return normalize_object_id(self.object_id)


@dataclass(frozen=True, slots=True)
class SimulationCommand:
    command: str
    target_zone: str | None
    expected_zone: str | None
    normal_routing_allowed: bool
    safe_stop_reason: str | None = None

    @classmethod
    def from_inference(cls, inference: InferenceResult, confidence_threshold: float) -> "SimulationCommand":
        expected_zone = SUPPORTED_ROUTING_COMMANDS.get(inference.command)

        if expected_zone is not None:
            if inference.target_zone != expected_zone:
                raise SimulationInputError(
                    f"Command {inference.command} requires target_zone={expected_zone}, got {inference.target_zone}"
                )
        elif inference.status == "ok":
            return cls(
                command=inference.command,
                target_zone=inference.target_zone,
                expected_zone=None,
                normal_routing_allowed=False,
                safe_stop_reason=f"unknown_command: {inference.command}",
            )

        if inference.status != "ok":
            return cls(
                command=inference.command,
                target_zone=inference.target_zone,
                expected_zone=expected_zone,
                normal_routing_allowed=False,
                safe_stop_reason=f"inference_status_not_ok: {inference.status}",
            )

        if inference.target_zone not in VALID_ZONES:
            raise SimulationInputError(f"target_zone must be one of B, C, D, got {inference.target_zone}")

        if inference.confidence is None:
            return cls(
                command=inference.command,
                target_zone=inference.target_zone,
                expected_zone=expected_zone,
                normal_routing_allowed=False,
                safe_stop_reason="confidence_missing",
            )

        if inference.confidence < confidence_threshold:
            return cls(
                command=inference.command,
                target_zone=inference.target_zone,
                expected_zone=expected_zone,
                normal_routing_allowed=False,
                safe_stop_reason=f"confidence_below_threshold: {inference.confidence:.6f} < {confidence_threshold:.6f}",
            )

        return cls(
            command=inference.command,
            target_zone=inference.target_zone,
            expected_zone=expected_zone,
            normal_routing_allowed=True,
            safe_stop_reason=None,
        )

    def to_dict(self) -> dict[str, Any]:
        return _json_ready(asdict(self))


@dataclass(frozen=True, slots=True)
class SimulationEvent:
    time_s: float
    event: str
    object_id: str
    command: str
    target_zone: str | None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": _round_float(self.time_s),
            "event": self.event,
            "object_id": self.object_id,
            "command": self.command,
            "target_zone": self.target_zone,
            "details": _json_ready(self.details),
        }

    def to_csv_row(self) -> dict[str, str]:
        data = self.to_dict()
        return {
            "time_s": f"{data['time_s']:.6f}",
            "event": str(data["event"]),
            "object_id": str(data["object_id"]),
            "command": str(data["command"]),
            "target_zone": "" if data["target_zone"] is None else str(data["target_zone"]),
            "details": json.dumps(data["details"], ensure_ascii=False, sort_keys=True),
        }


@dataclass(frozen=True, slots=True)
class TrajectoryPoint:
    time_s: float
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    zone_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": _round_float(self.time_s),
            "x": _round_float(self.position_m[0]),
            "y": _round_float(self.position_m[1]),
            "z": _round_float(self.position_m[2]),
            "vx": _round_float(self.velocity_m_s[0]),
            "vy": _round_float(self.velocity_m_s[1]),
            "vz": _round_float(self.velocity_m_s[2]),
            "zone_hint": self.zone_hint,
        }

    def to_csv_row(self) -> dict[str, str]:
        data = self.to_dict()
        return {
            "time_s": f"{data['time_s']:.6f}",
            "x": f"{data['x']:.6f}",
            "y": f"{data['y']:.6f}",
            "z": f"{data['z']:.6f}",
            "vx": f"{data['vx']:.6f}",
            "vy": f"{data['vy']:.6f}",
            "vz": f"{data['vz']:.6f}",
            "zone_hint": "" if data["zone_hint"] is None else str(data["zone_hint"]),
        }


@dataclass(frozen=True, slots=True)
class SimulationResult:
    status: SimulationStatus
    success: bool
    object_id: str
    class_id: str | None
    target_zone: str | None
    command: str
    final_zone: str | None
    final_position_m: tuple[float, float, float]
    duration_s: float
    steps: int
    events_file: str | None
    trajectory_file: str | None
    error: str | None = None
    debug_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "success": self.success,
            "object_id": self.object_id,
            "class_id": self.class_id,
            "target_zone": self.target_zone,
            "command": self.command,
            "final_zone": self.final_zone,
            "final_position_m": [_round_float(value) for value in self.final_position_m],
            "duration_s": _round_float(self.duration_s),
            "steps": self.steps,
            "events_file": self.events_file,
            "trajectory_file": self.trajectory_file,
            "error": self.error,
            "debug_file": self.debug_file,
        }


def load_inference_json(path: Path) -> InferenceResult:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SimulationInputError(f"Malformed JSON: {exc}") from exc
    except OSError as exc:
        raise SimulationInputError(f"Cannot read inference JSON: {exc}") from exc
    return InferenceResult.from_dict(data)


def dimensions_for_inference(inference: InferenceResult) -> tuple[float, float, float]:
    if inference.dimensions_m is not None:
        return inference.dimensions_m
    if inference.normalized_object_id in OBJECT_DIMENSIONS_M:
        return OBJECT_DIMENSIONS_M[inference.normalized_object_id]
    return _dimensions_from_visual_features(inference) or DEFAULT_DIMENSIONS_M


def product_shape_for_inference(inference: InferenceResult) -> str:
    """Выбрать визуальную форму товара по semantic id и CV-признакам, переданным из inference."""

    known_shape = product_shape_for_object_id(inference.object_id)
    if known_shape != "box":
        return known_shape

    features = _visual_features(inference)
    if features is None:
        return "cylinder" if inference.class_id == "D" else "box"

    elongation = _feature_number(features, "elongation", 1.0)
    aspect_ratio = _feature_number(features, "aspect_ratio", 1.0)
    if elongation >= 3.0 or aspect_ratio >= 2.4 or aspect_ratio <= 0.42:
        return "elongated_box"
    if inference.class_id == "D":
        return "cylinder"
    return "box"


def product_shape_for_object_id(object_id: str) -> str:
    normalized = normalize_object_id(object_id)
    if normalized in CYLINDER_OBJECT_HINTS:
        return "cylinder"
    if normalized in ELONGATED_OBJECT_HINTS:
        return "elongated_box"
    return "box"


def _dimensions_from_visual_features(inference: InferenceResult) -> tuple[float, float, float] | None:
    """Оценить демонстрационные размеры неизвестного фото-объекта по bbox/маске."""

    features = _visual_features(inference)
    if features is None:
        return None

    width_ratio = _feature_number(features, "width_ratio", 0.25)
    height_ratio = _feature_number(features, "height_ratio", 0.20)
    area_ratio = _feature_number(features, "area_ratio", 0.05)
    fill_ratio = _feature_number(features, "fill_ratio", 0.65)

    width_m = _clamp(width_ratio * 1.15, 0.06, 0.52)
    length_m = _clamp(height_ratio * 1.35, 0.06, 0.56)
    height_m = _clamp((area_ratio / max(fill_ratio, 0.15)) ** 0.5 * 0.42, 0.05, 0.34)

    if inference.class_id == "D":
        radius_like = _clamp(min(width_m, length_m), 0.06, 0.32)
        return radius_like, radius_like, _clamp(max(width_m, length_m, height_m), 0.08, 0.42)

    if inference.class_id == "C" and area_ratio > 0.20:
        return max(width_m, 0.46), max(length_m, 0.36), max(height_m, 0.28)

    if inference.class_id == "C" and area_ratio < 0.004:
        return min(width_m, 0.05), min(length_m, 0.05), min(height_m, 0.05)

    return width_m, length_m, height_m


def _visual_features(inference: InferenceResult) -> dict[str, Any] | None:
    features = inference.raw.get("visual_features") or inference.raw.get("features")
    return features if isinstance(features, dict) else None


def _feature_number(features: dict[str, Any], key: str, fallback: float) -> float:
    value = features.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return fallback
    return float(value)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, float(value)))


def normalize_object_id(value: str) -> str:
    normalized = value.strip().lower()
    for source, target in {
        " ": "_",
        "-": "_",
        ".": "_",
        "×": "х",
    }.items():
        normalized = normalized.replace(source, target)
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.strip("_")


def _parse_required_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SimulationInputError(f"{field_name} must be a non-empty string")
    return value.strip()


def _parse_optional_string(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise SimulationInputError(f"{field_name} must be a string or null")
    return value.strip()


def _parse_confidence(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SimulationInputError("confidence must be a number or null")
    confidence = float(value)
    if not 0.0 <= confidence <= 1.0:
        raise SimulationInputError("confidence must be in range [0, 1]")
    return confidence


def _parse_bbox(value: Any) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 4:
        raise SimulationInputError("bbox must be a list of four numbers or null")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise SimulationInputError("bbox values must be numbers")
        result.append(int(round(float(item))))
    x1, y1, x2, y2 = result
    if x2 <= x1 or y2 <= y1:
        raise SimulationInputError("bbox must have positive width and height")
    return x1, y1, x2, y2


def _parse_dimensions_mm(value: Any) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 3:
        raise SimulationInputError("dimensions_mm must be a list of three positive numbers")
    values = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise SimulationInputError("dimensions_mm values must be numbers")
        meters = float(item) / 1000.0
        if meters <= 0.0:
            raise SimulationInputError("dimensions_mm values must be positive")
        values.append(meters)
    return values[0], values[1], values[2]


def _round_float(value: float) -> float:
    return round(float(value), 6)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
