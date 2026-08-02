import json

from system.scripts.cv_compare import collect_comparison_rows, format_optional_float


def test_collect_comparison_rows_reads_classical_and_calibrator_summaries(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "cv_baseline" / "rgb-warm").mkdir(parents=True)
    (dataset / "cv_baseline" / "rgb-warm" / "summary.json").write_text(
        json.dumps(
            {
                "samples": 10,
                "mean_iou": 0.6,
                "median_iou": 0.7,
                "iou_at_0_50": 8,
                "iou_at_0_75": 3,
                "missed": 1,
                "errors": 0,
            }
        ),
        encoding="utf-8",
    )
    (dataset / "cv_baseline" / "rgb-warm-bbox-calibrator").mkdir(parents=True)
    (dataset / "cv_baseline" / "rgb-warm-bbox-calibrator" / "summary.json").write_text(
        json.dumps(
            {
                "by_split": {
                    "test": {
                        "samples": 4,
                        "mean_iou": 0.72,
                        "median_iou": 0.75,
                        "mean_raw_iou": 0.65,
                        "median_raw_iou": 0.66,
                        "iou_at_0_50": 4,
                        "iou_at_0_75": 2,
                        "raw_iou_at_0_50": 3,
                        "raw_iou_at_0_75": 1,
                        "missed": 0,
                        "errors": 0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    rows = collect_comparison_rows(dataset)

    assert [(row.baseline, row.split) for row in rows] == [
        ("rgb-warm", "all"),
        ("rgb-warm/raw-on-calibrator-split", "test"),
        ("rgb-warm-bbox-calibrator", "test"),
    ]
    assert rows[-1].mean_iou == 0.72


def test_format_optional_float_uses_dash_for_missing_values():
    assert format_optional_float(None) == "-"
    assert format_optional_float(0.1234) == "0.123"
