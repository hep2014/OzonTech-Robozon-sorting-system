from pathlib import Path

import numpy as np
from PIL import Image

from system.scripts.models import AnalysisResult
from system.scripts.pipeline import analyze_file
from system.scripts.product_pipeline import (
    analysis_to_inference,
    load_product_config,
    run_image_pipeline,
    run_manual_simulation,
    save_product_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_analysis_to_inference_uses_product_routing():
    analysis = AnalysisResult(
        object_id="sample",
        source_file="system/models/sample.stl",
        source_format="stl",
        dimensions_mm=(300.0, 200.0, 200.0),
        is_dimension_valid=True,
        has_circular_section=False,
        circularity_score=None,
        circular_axis=None,
        circular_slice_count=0,
        class_id="B",
        class_name="Подходит для сортировки",
        target_zone="B",
        reason="dimensions_valid_and_no_circular_section",
        mesh_is_watertight=True,
        geometry_method="trimesh_stl",
        processing_status="ok",
    )

    payload = analysis_to_inference(analysis, load_product_config())

    assert payload["command"] == "route_to_zone_b"
    assert payload["status"] == "ok"
    assert payload["confidence"] == 1.0
    assert payload["dimensions_mm"] == [300.0, 200.0, 200.0]


def test_manual_simulation_run_writes_product_run(tmp_path):
    config = load_product_config()
    config["paths"] = dict(config["paths"])
    config["paths"]["runs_dir"] = str(tmp_path)
    config["simulation"] = dict(config["simulation"])
    config["simulation"]["mode"] = "direct"
    config["simulation"]["realtime"] = False

    run = run_manual_simulation(
        {
            "object_id": "manual_zone_d",
            "class_id": "D",
            "target_zone": "D",
            "command": "route_to_zone_d",
            "status": "ok",
            "bbox": None,
            "confidence": 1.0,
            "dimensions_mm": [220.0, 220.0, 260.0],
        },
        config,
    )

    run_dir = Path(run["artifacts"]["run_dir"])
    assert run["source_type"] == "manual_simulation"
    assert run["simulation"]["status"] == "completed"
    assert run["simulation"]["final_zone"] == "D"
    assert (run_dir / "run.json").exists()
    assert (run_dir / "simulation" / "simulation_result.json").exists()


def test_product_config_can_be_saved_to_json(tmp_path):
    config = load_product_config()
    config["simulation"]["seed"] = 777
    config_path = tmp_path / "pipeline.json"

    saved = save_product_config(config, config_path)

    assert saved["simulation"]["seed"] == 777
    assert load_product_config(config_path)["simulation"]["seed"] == 777


def test_step_extension_is_supported_for_uploaded_cad(tmp_path):
    source = PROJECT_ROOT / "system" / "models" / "Короб 300х200х200.stp"
    step_copy = tmp_path / "box_300_200_200.step"
    step_copy.write_bytes(source.read_bytes())

    result = analyze_file(step_copy)

    assert result.processing_status == "ok"
    assert result.source_format == "step"
    assert result.class_id == "B"


def test_image_pipeline_routes_unknown_photo_with_visual_explanation(tmp_path):
    config = load_product_config()
    config["paths"] = dict(config["paths"])
    config["paths"]["runs_dir"] = str(tmp_path / "runs")
    config["simulation"] = dict(config["simulation"])
    config["simulation"]["mode"] = "direct"
    config["simulation"]["realtime"] = False
    config["cv"] = dict(config.get("cv", {}))
    config["cv"]["detector"] = "visual_baseline"

    image = np.full((120, 160, 3), 235, dtype=np.uint8)
    yy, xx = np.ogrid[:120, :160]
    mask = ((xx - 80) ** 2) / (28**2) + ((yy - 60) ** 2) / (28**2) <= 1.0
    image[mask] = [60, 115, 230]
    image_path = tmp_path / "unknown_round.png"
    Image.fromarray(image).save(image_path)

    run = run_image_pipeline(image_path, product_config=config)

    assert run["source_type"] == "image"
    assert run["inference"]["class_id"] == "D"
    assert run["inference"]["classification_source"] == "visual_baseline"
    assert run["inference"]["visual_features"]["circularity"] > 0.5
    assert run["inference"]["visual_decision"]["class_id"] == "D"
    assert run["simulation"]["final_zone"] == "D"
