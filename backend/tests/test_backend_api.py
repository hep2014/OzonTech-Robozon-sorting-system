import copy
import csv
import io
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import backend.main as backend_main
from backend.services import animation_service, config_service
from system.scripts.product_pipeline import load_product_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def make_test_client(tmp_path, monkeypatch):
    config = copy.deepcopy(load_product_config())
    config["paths"] = dict(config["paths"])
    config["paths"]["uploads_dir"] = str(tmp_path / "backend" / "storage" / "uploads")
    config["paths"]["runs_dir"] = str(tmp_path / "backend" / "runs")
    config["simulation"] = dict(config["simulation"])
    config["simulation"]["mode"] = "direct"
    config["simulation"]["realtime"] = False
    config["cv"] = dict(config.get("cv", {}))
    config["cv"]["detector"] = "visual_baseline"
    config_path = tmp_path / "pipeline.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(config_service, "CONFIG_PATH", config_path)
    monkeypatch.setattr(config_service, "CONFIG", config)
    monkeypatch.setattr(animation_service, "animation_config", lambda: load_product_config(config_path))
    return TestClient(backend_main.app), config


def test_health_endpoint_returns_product_status(tmp_path, monkeypatch):
    client, _config = make_test_client(tmp_path, monkeypatch)
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["pybullet"] is True


def test_cad_storage_and_animation_accept_step_file(tmp_path, monkeypatch):
    client, config = make_test_client(tmp_path, monkeypatch)
    source, _model_name = expected_model(expected_class="B", file_format="stp")

    upload_response = client.post(
        "/api/storage/cad",
        files={"file": ("sample.step", io.BytesIO(source.read_bytes()), "application/step")},
    )

    assert upload_response.status_code == 200
    stored = upload_response.json()
    assert stored["kind"] == "cad"
    assert stored["id"].endswith(".step")
    assert Path(config["paths"]["uploads_dir"], "cad", stored["id"]).exists()

    storage_response = client.get("/api/storage")
    assert storage_response.status_code == 200
    assert [item["id"] for item in storage_response.json()["cad"]] == [stored["id"]]

    run_response = client.post("/api/animation/cad", json={"file_id": stored["id"]})

    assert run_response.status_code == 200
    data = run_response.json()
    assert data["source_type"] == "model"
    assert data["inference"]["class_id"] == "B"
    assert data["simulation"]["status"] == "completed"
    assert data["simulation"]["final_zone"] == "B"


def test_image_storage_and_animation_runs_photo_pipeline(tmp_path, monkeypatch):
    client, config = make_test_client(tmp_path, monkeypatch)
    stream = warm_object_image()

    upload_response = client.post(
        "/api/storage/image",
        files={"file": ("sample.png", stream, "image/png")},
    )

    assert upload_response.status_code == 200
    stored = upload_response.json()
    assert stored["kind"] == "images"
    assert Path(config["paths"]["uploads_dir"], "images", stored["id"]).exists()

    run_response = client.post(
        "/api/animation/image",
        json={"file_id": stored["id"]},
    )

    assert run_response.status_code == 200
    data = run_response.json()
    assert data["source_type"] == "image"
    assert data["inference"]["class_id"] == "B"
    assert data["simulation"]["status"] == "completed"
    assert data["simulation"]["final_zone"] == "B"


def test_manual_animation_endpoint_runs_gui_contract_route(tmp_path, monkeypatch):
    client, _config = make_test_client(tmp_path, monkeypatch)

    response = client.post("/api/animation/manual", json={"target_zone": "D"})

    assert response.status_code == 200
    data = response.json()
    assert data["source_type"] == "manual_simulation"
    assert data["simulation"]["status"] == "completed"
    assert data["simulation"]["final_zone"] == "D"


def expected_model(*, expected_class: str, file_format: str) -> tuple[Path, str]:
    """Найти модель в CSV без привязки теста к кириллическому имени файла."""

    index_path = PROJECT_ROOT / "system" / "models" / "expected_classes.csv"
    with index_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["expected_class"] == expected_class and row["format"] == file_format:
                return PROJECT_ROOT / row["file"], row["model_name"]
    raise AssertionError(f"Не найдена модель класса {expected_class} в формате {file_format}")


def warm_object_image() -> io.BytesIO:
    """Создать простую картинку с теплым объектом для RGB baseline."""

    image = np.full((100, 140, 3), 235, dtype=np.uint8)
    image[38:66, 54:90] = [196, 142, 103]
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    stream.seek(0)
    return stream
