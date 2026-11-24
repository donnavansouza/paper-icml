"""The midpoint run: the midpoint equals the integrated-gradients run's measurement with one step; the join with the integrated-gradients run, the agreement with the gradient-location run and the declared cell
reading on fabricated rows; and on the tiny model a parent Stage 2 pass, an integrated-gradients pass and midpoint (dev freezes, test runs once)."""

from __future__ import annotations

import json
import zipfile

import pytest
import yaml

from data_fixtures import REPO
from saeselect.provenance import EngineeringFailed
from saeselect.runner import execute
from saeselect.stages import integrated_gradients as G
from saeselect.stages import midpoint as M
from saeselect.stages import selection as S2


def test_midpoint_is_integrated_gradients_with_one_step(tiny_model, input_ids):
    import torch

    from saeselect.readout import AnswerSets
    from saeselect.stages.gradient_location import point_scores
    from saeselect.stages.joint_selection import path_gradient, scores_from_gradient

    class P:
        def __init__(self):
            g = torch.Generator().manual_seed(0)
            self.ids, self.positions, self.readout = input_ids[0].tolist(), [3, 4], input_ids.shape[1] - 1
            self.full = torch.randn(2, tiny_model.d_model, generator=g)
            self.da, self.W = torch.randn(2, 3, generator=g), torch.randn(3, tiny_model.d_model, generator=g)
            self.pool = [7, 8, 9]
            self.t = type("T", (), {"answers": AnswerSets(plus=(5,), minus=(7,))})()

    p = P()
    mid = point_scores(tiny_model, p, 2, n_steps=2, mode="fp32_full", checkpointed=False)["MID"]
    one = scores_from_gradient(p, path_gradient(tiny_model, p, 2, n_steps=1, mode="fp32_full", checkpointed=False))
    assert all(abs(mid[f] - one[f]) < 1e-5 * max(1.0, abs(one[f])) for f in p.pool)


def _row(trial: str, f_mid: float, cell=(12, "concept")) -> dict:
    return {"trial": trial, "pair": trial, "relation": "R", "layer": cell[0], "site": cell[1], "full_gain": 2.0, "full_norm": 2.0,
            "sets": {"MID": {"4": {"F": f_mid, "rho": 0.5}}}, "metrics": {"MID": 0.1}}


def test_join_with_the_ig_run_counts_the_trials_without_a_stored_set():
    rows = {"p": [_row("a", 0.5), _row("b", 0.6)]}
    stored = [{"parent": "p", "trial": "a", "layer": 12, "site": "concept", "ig": {"M1": 0.2, "sets": {"4": {"F": 0.7, "norms": [1.0, 1.0]}}}},
              {"parent": "other", "trial": "b", "layer": 12, "site": "concept", "ig": {"M1": 0.2, "sets": {"4": {"F": 0.9, "norms": [1.0, 1.0]}}}}]
    assert M.join_ig(rows, stored) == (1, 2)
    assert rows["p"][0]["sets"]["IG"]["4"] == {"F": 0.7, "rho": 0.5} and "IG" not in rows["p"][1]["sets"]


def _loc(trial: str, f: float) -> dict:
    return {"parent": "p", "trial": trial, "layer": 12, "site": "concept", "profile": {"MID": f}}


def test_agreement_with_loc():
    rows = {"p": [_row("a", 0.5), _row("b", 0.6), _row("c", 0.1, cell=(24, "concept"))]}
    got = M.location_agreement(rows, {"p": 4}, [_loc("a", 0.5), _loc("b", 0.7)], {"p": "12/concept", "absent": "12/concept"})
    assert set(got) == {"p"} and (got["p"]["trials"], got["p"]["matched"]) == (2, 2)
    assert got["p"]["mean_abs_F"] == pytest.approx(0.05)


@pytest.mark.parametrize("agreement, ok", [
    ({"trials": 100, "matched": 100, "mean_abs_F": 1e-7}, True),
    ({"trials": 100, "matched": 99, "mean_abs_F": 1e-7}, True),
    ({"trials": 100, "matched": 1, "mean_abs_F": 0.0}, False),  # one reference among 100 is not agreement
    ({"trials": 100, "matched": 100, "mean_abs_F": 0.2}, False),  # a large discrepancy never sets its own bound
    ({"trials": 100, "matched": 100, "mean_abs_F": float("nan")}, False),
    ({"trials": 0, "matched": 0, "mean_abs_F": None}, False),
])
def test_location_agreement_gate(agreement, ok):
    a = {"p": {"cell": "12/concept", **agreement}}
    if ok:
        M.check_location(a, ceiling=0.01, max_unmatched_share=0.01)
    else:
        with pytest.raises(EngineeringFailed):
            M.check_location(a, ceiling=0.01, max_unmatched_share=0.01)


def test_duplicate_stored_trial_fails_loudly():
    with pytest.raises(EngineeringFailed):
        M.location_agreement({"p": [_row("a", 0.5)]}, {"p": 4}, [_loc("a", 0.5), _loc("a", 0.5)], {"p": "12/concept"})


@pytest.mark.parametrize("flags, want", [
    ((True, True, False, False), "practically better"),
    ((False, True, True, False), "above zero within the margin"),
    ((False, False, True, False), "equivalent"),
    ((False, True, False, False), "better"),
    ((False, False, False, True), "worse"),
    ((False, False, False, False), "inconclusive"),
])
def test_adjusted_verdict(flags, want):
    keys = ("practically_better_adjusted", "better_after_holm", "equivalent_adjusted", "worse_adjusted")
    assert M.adjusted_verdict(dict(zip(keys, flags))) == want


@pytest.mark.parametrize("informative, ig_mid, mid_atp, want", [
    (False, {"practically_better": False, "equivalent": True, "worse": False}, {"better": True}, "outside the informative set"),
    (True, None, {"better": True}, "unresolved"),
    (True, {"practically_better": True, "equivalent": False, "worse": False}, {"better": True}, "MID falls short"),
    (True, {"practically_better": False, "equivalent": True, "worse": False}, {"better": True}, "MID matches IG"),
    (True, {"practically_better": False, "equivalent": True, "worse": False}, {"better": False}, "unresolved"),
    (True, {"practically_better": False, "equivalent": False, "worse": True}, {"better": True}, "MID leads IG"),
    (True, {"practically_better": False, "equivalent": True, "worse": True}, {"better": True}, "MID matches IG"),
    (True, {"practically_better": False, "equivalent": False, "worse": False}, {"better": True}, "unresolved"),
])
def test_cell_reading(informative, ig_mid, mid_atp, want):
    assert M.cell_reading(informative, ig_mid, mid_atp) == want


def test_toolkit_difference_uses_the_frozen_choice():
    r = {"relation": "R", "layer": 12, "site": "concept", "full_gain": 2.0, "sets": {"A": {"4": {"F": 0.6}}, "B": {"4": {"F": 0.5}}}}
    choices = {"R": {"12/concept": {"with_jl": "A", "base": "B"}}}
    assert M.toolkit_diff(choices, 4, 1.0)(r) == pytest.approx(0.1)
    assert M.toolkit_diff(choices, 4, 1.0, ["24/concept"])(r) is None
    assert M.toolkit_diff(choices, 4, 3.0)(r) is None


@pytest.mark.integration
def test_midpoint_dev_freezes_and_test_runs_once(tmp_path, git_repo):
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
    fp2 = json.loads(frozen.read_text(encoding="utf-8"))
    cell, pk = fp2["eligible_cells"][0], int(fp2["primary_k"])
    parent = {"key": "tiny", "frozen": str(frozen), "dev_run": str(dev), "test_run": str(test)}

    ig_cfg = yaml.safe_load((REPO / "configs/extensions/integrated_gradients.yaml").read_text(encoding="utf-8"))
    ig_cfg.update(parents={name: [parent]}, ig_steps=2)
    cfg_ig = tmp_path / "integrated_gradients.yaml"
    cfg_ig.write_text(yaml.safe_dump(ig_cfg), encoding="utf-8")
    d_ig, t_ig = tmp_path / "runs" / "integrated-gradients-dev", tmp_path / "runs" / "integrated-gradients-test"
    assert execute("integrated-gradients", {"config": str(cfg_ig), "model": str(model), "phase": "dev", "out": str(d_ig), "device": "cpu"}, G.run,
                   printer=lambda _: None, repo_root=git_repo) == 0
    assert execute("integrated-gradients", {"config": str(cfg_ig), "phase": "test", "frozen": str(d_ig / "frozen_protocol.json"), "out": str(t_ig), "device": "cpu"},
                   G.run, printer=lambda _: None, repo_root=git_repo) == 0

    # A first pass produces MID, from which the gradient-location reference of the gate is written.
    mid_cfg = yaml.safe_load((REPO / "configs/extensions/midpoint.yaml").read_text(encoding="utf-8"))
    empty = tmp_path / "location-empty.zip"
    with zipfile.ZipFile(empty, "w") as z:
        z.writestr("trials.jsonl", "")
    mid_cfg.update(parents={name: [parent]}, seen_cells={},
               ig_results={name: {"dev": str(d_ig / "results.zip"), "test": str(t_ig / "results.zip")}},
               location_results={"dev": str(empty), "test": str(empty)})
    probe_cfg = tmp_path / "midpoint-probe.yaml"
    probe_cfg.write_text(yaml.safe_dump(mid_cfg), encoding="utf-8")
    probe = tmp_path / "runs" / "midpoint-probe"
    assert execute("midpoint", {"config": str(probe_cfg), "model": str(model), "phase": "dev", "out": str(probe), "device": "cpu"}, M.run,
                   printer=lambda _: None, repo_root=git_repo) == 0

    with zipfile.ZipFile(probe / "results.zip") as z:
        row = json.loads(z.read("trials.jsonl").decode().splitlines()[0])
    entry = row["mid"]["sets"][str(pk)]
    assert "selected" in entry and set(entry["active"]) <= set(entry["selected"]) and "ig" not in row
    probe_test = tmp_path / "runs" / "midpoint-probe-test"
    code = execute("midpoint", {"config": str(probe_cfg), "phase": "test", "frozen": str(probe / "frozen_protocol.json"), "out": str(probe_test),
                                "device": "cpu"}, M.run, printer=lambda _: None, repo_root=git_repo)
    assert code == 0, (probe_test / "SUMMARY.md").read_text(encoding="utf-8")

    # The dev run with the agreement reference on the declared seen cell.
    ref = tmp_path / "location-dev.zip"
    with zipfile.ZipFile(probe / "results.zip") as z:
        rows = [json.loads(x) for x in z.read("trials.jsonl").decode().splitlines()]
    with zipfile.ZipFile(ref, "w") as z:
        z.writestr("trials.jsonl", "".join(json.dumps({"parent": r["parent"], "trial": r["trial"], "layer": r["layer"], "site": r["site"],
                                                       "profile": {"MID": r["mid"]["sets"][str(pk)]["F"]}}) + "\n" for r in rows))
    mid_cfg.update(seen_cells={"tiny": cell}, location_results={"dev": str(ref), "test": str(empty)})
    cfg = tmp_path / "midpoint.yaml"
    cfg.write_text(yaml.safe_dump(mid_cfg), encoding="utf-8")
    lines: list[str] = []
    d = tmp_path / "runs" / "midpoint-dev"
    code = execute("midpoint", {"config": str(cfg), "model": str(model), "phase": "dev", "out": str(d), "device": "cpu"}, M.run,
                   printer=lines.append, repo_root=git_repo)
    err = (d / "error.txt").read_text(encoding="utf-8") if (d / "error.txt").exists() else ""
    assert code == 0 and "FROZEN_AWAITING_APPROVAL" in lines[-1], (d / "SUMMARY.md").read_text(encoding="utf-8") + err
    fp = json.loads((d / "frozen_protocol.json").read_text(encoding="utf-8"))
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    assert rep["location_agreement"]["tiny"]["mean_abs_F"] < 1e-6 and rep["location_agreement"]["tiny"]["matched"] == rep["location_agreement"]["tiny"]["trials"] > 0
    assert rep["ig_missing"] == 0 and rep["atp_parity_max"] < 1e-6 and not rep["parity_excluded"]
    assert set(fp["toolkit_choices"]["tiny"]) == {"one_gradient", "no_gradient"}
    assert sum("toolkit" in k for k in rep["analysis"]["family"]) == 1 and len(rep["analysis"]["family_no_gradient"]) == 1
    assert rep["analysis"]["cells"][f"tiny | {cell}"]["seen_in_location_run"]
    assert all(r in ("MID matches IG", "MID falls short", "MID leads IG", "unresolved", "outside the informative set")
               for r in (v["reading"] for v in rep["analysis"]["cells"].values()))
    assert all(v is None or "adjusted_verdict" in v for v in rep["analysis"]["family"].values())

    # A test whose the gradient-location run reference holds none of the declared seen cell's trials stops at the agreement gate.
    t0 = tmp_path / "runs" / "midpoint-test"
    code = execute("midpoint", {"config": str(cfg), "phase": "test", "frozen": str(d / "frozen_protocol.json"), "out": str(t0), "device": "cpu"}, M.run,
                   printer=lambda _: None, repo_root=git_repo)
    assert code != 0 and "location_agreement" in (t0 / "SUMMARY.md").read_text(encoding="utf-8")
