import json
from pathlib import Path

from kalman_mtt.cli import main


def test_cli_writes_plot_and_metrics_json(tmp_path: Path):
    plot = tmp_path / "demo.png"
    metrics_path = tmp_path / "metrics.json"

    exit_code = main(
        [
            "--duration",
            "15",
            "--seed",
            "3",
            "--clutter",
            "5",
            "--output",
            str(plot),
            "--json",
            str(metrics_path),
        ]
    )

    assert exit_code == 0
    assert plot.exists()
    assert plot.stat().st_size > 20_000  # a real PNG, not an empty placeholder

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["scenario"] == "crossing"
    assert payload["n_targets"] == 4
    assert payload["n_frames"] == 16
    assert set(payload["metrics"]) >= {
        "rmse_position_m",
        "rmse_velocity_mps",
        "mean_track_purity",
        "mean_confirmed_tracks",
        "false_track_ratio",
    }
    assert len(payload["metrics"]["per_step_confirmed_tracks"]) == 16


def test_cli_supports_dense_scenario(tmp_path: Path):
    plot = tmp_path / "dense.png"

    exit_code = main(
        ["--scenario", "dense", "--duration", "8", "--output", str(plot)]
    )

    assert exit_code == 0
    assert plot.exists()


def test_cli_handles_zero_detection_probability(tmp_path: Path):
    plot = tmp_path / "nodet.png"

    exit_code = main(
        [
            "--scenario",
            "dense",
            "--duration",
            "5",
            "--pd",
            "0.0",
            "--clutter",
            "2",
            "--output",
            str(plot),
        ]
    )

    assert exit_code == 0
    assert plot.exists()


def test_cli_rejects_invalid_arguments(capsys, tmp_path: Path):
    plot = tmp_path / "bad.png"
    assert main(["--duration", "0", "--output", str(plot)]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["--pd", "1.5", "--output", str(plot)]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["--confirm-hits", "8", "--confirm-window", "4", "--output", str(plot)]) == 2
    assert "error:" in capsys.readouterr().err
