"""End-to-end smoke test of the experiment runner on a short scenario."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from aerotrace.experiments.run_2d import main


def test_runner_writes_all_outputs(tmp_path: Path, base_config_dict: dict[str, Any]) -> None:
    cfg = base_config_dict
    cfg["timing"]["duration_s"] = 10.0
    cfg["outages_s"] = [[4.0, 7.0]]
    cfg["filter"] = {"accel_noise_std": 0.05, "position_noise_std": 2.0}
    cfg_path = tmp_path / "short.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"

    assert main(["--config", str(cfg_path), "--output", str(out), "--trials", "3"]) == 0

    for name in ("config.yaml", "metrics.json", "estimates.npz", "trials.json",
                 "trajectory.png", "errors.png", "innovations.png"):
        assert (out / name).is_file(), name
        assert (out / name).stat().st_size > 0

    metrics = json.loads((out / "metrics.json").read_text())
    labels = [e["label"] for e in metrics["estimators"]]
    assert labels == ["Dead reckoning", "Kalman filter"]
    assert metrics["provenance"]["seed"] == cfg["seed"]
    assert "synthetic" in metrics["provenance"]["data"]

    trials = json.loads((out / "trials.json").read_text())
    assert trials["seeds"] == [cfg["seed"] + i for i in range(3)]


def test_runner_is_reproducible(tmp_path: Path, base_config_dict: dict[str, Any]) -> None:
    cfg = base_config_dict
    cfg["timing"]["duration_s"] = 5.0
    cfg["filter"] = {"accel_noise_std": 0.05, "position_noise_std": 2.0}
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    results = []
    for run in ("a", "b"):
        main(["--config", str(cfg_path), "--output", str(tmp_path / run), "--no-plots"])
        results.append(json.loads((tmp_path / run / "metrics.json").read_text())["estimators"])
    assert results[0] == results[1]
