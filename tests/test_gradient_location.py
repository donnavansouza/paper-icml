"""The gradient-location run: IG as the mean of the 16 path-point scores, and on the tiny model a parent Stage 2 dev and test pass read by gradient-location
(dev freezes with predictions and the IG agreement bound, test runs once)."""

from __future__ import annotations

import json

import pytest
import yaml

from data_fixtures import REPO
from saeselect.runner import execute
from saeselect.stages import gradient_location as W
from saeselect.stages import selection as S2


@pytest.mark.integration
def test_gradient_location_dev_freezes_and_test_runs_once(tmp_path, git_repo):
    from test_inventory import _build, _tiny_model_config
    from test_selection import _config, _stage0

    _build(tmp_path)
    model = _tiny_model_config(tmp_path)
    name = yaml.safe_load(model.read_text())["name"]
    config = _config(tmp_path, name, _stage0(tmp_path, model))
    dev, test = tmp_path / "runs" / "s2-dev", tmp_path / "runs" / "s2-test"
    opts = {"config": str(config), "model": str(model), "phase": "dev", "out": str(dev), "device": "cpu"}
    assert execute("select", opts, S2.run, printer=lambda _: None, repo_root=git_repo) == 0
    frozen = dev / "frozen_protocol.json"
    assert execute("select", {**opts, "phase": "test", "frozen": str(frozen), "out": str(test)}, S2.run, printer=lambda _: None, repo_root=git_repo) == 0
    cell = json.loads(frozen.read_text(encoding="utf-8"))["eligible_cells"][0]

    loc_cfg = yaml.safe_load((REPO / "configs/extensions/gradient_location.yaml").read_text(encoding="utf-8"))
    contrasts = [f"{a} - {b}" for a, b in loc_cfg["contrasts"]]
    loc_cfg.update(parents={name: [{"key": "tiny", "frozen": str(frozen), "dev_run": str(dev), "test_run": str(test)}]}, ig_results=None,
               min_active=1, ig_steps=4,
               family_F=[{"parent": "tiny", "cell": cell, "contrast": c, "fraction": 1.0, "quantity": "F"} for c in contrasts],
               family_N=[{"parent": "tiny", "cell": cell, "contrast": c, "fraction": 1.0, "quantity": "N"} for c in contrasts[:2]])
    cfg = tmp_path / "gradient_location.yaml"
    cfg.write_text(yaml.safe_dump(loc_cfg), encoding="utf-8")
    lines: list[str] = []
    d = tmp_path / "runs" / "gradient-location-dev"
    code = execute("gradient-location", {"config": str(cfg), "phase": "dev", "out": str(d), "device": "cpu"}, W.run, printer=lines.append, repo_root=git_repo)
    err = (d / "error.txt").read_text(encoding="utf-8") if (d / "error.txt").exists() else ""
    assert code == 0 and "FROZEN_AWAITING_APPROVAL" in lines[-1], (d / "SUMMARY.md").read_text(encoding="utf-8") + err
    fp = json.loads((d / "frozen_protocol.json").read_text(encoding="utf-8"))
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    assert fp["predictions"] and fp["ig_agreement_bound"] == 0.01 and rep["parity_max"] < 1e-6 and not rep["parity_excluded"]
    prof = rep["analysis"]["profile"]["tiny"]
    assert {"SRC", "MID", "IG", "P0", "P3", "ATP", "JL-OUT"} <= set(prof)
    assert len(rep["analysis"]["family"]) == 4 and len(rep["analysis"]["family_N"]) == 2
    t = tmp_path / "runs" / "gradient-location-test"
    code = execute("gradient-location", {"config": str(cfg), "phase": "test", "frozen": str(d / "frozen_protocol.json"), "out": str(t), "device": "cpu"},
                   W.run, printer=lambda _: None, repo_root=git_repo)
    assert code == 0, (t / "SUMMARY.md").read_text(encoding="utf-8")


def test_ig_is_the_mean_of_the_path_point_scores(tiny_model, input_ids):
    """On the tiny model, IG from point_scores equals the joint-selection run's score from the mean gradient."""
    import torch

    from saeselect.readout import AnswerSets
    from saeselect.stages.joint_selection import path_gradient, scores_from_gradient

    class P:  # a minimal prompt: two positions, three features
        def __init__(self):
            g = torch.Generator().manual_seed(0)
            self.ids, self.positions, self.readout = input_ids[0].tolist(), [3, 4], input_ids.shape[1] - 1
            self.full = torch.randn(2, tiny_model.d_model, generator=g)
            self.da, self.W = torch.randn(2, 3, generator=g), torch.randn(3, tiny_model.d_model, generator=g)
            self.pool = [7, 8, 9]
            self.t = type("T", (), {"answers": AnswerSets(plus=(5,), minus=(7,))})()

    p = P()
    pts = W.point_scores(tiny_model, p, 2, n_steps=4, mode="fp32_full", checkpointed=False)
    ref = scores_from_gradient(p, path_gradient(tiny_model, p, 2, n_steps=4, mode="fp32_full", checkpointed=False))
    assert set(pts) >= {"SRC", "MID", "IG", "P0", "P3"}
    assert all(abs(pts["IG"][f] - ref[f]) < 1e-4 * max(1.0, abs(ref[f])) for f in p.pool)
