"""The equal-size test and the integrated-gradients run: the family tests (verdict, Holm, margin tests), the decomposition analysis reproduction gate and the derived predictions on
fabricated trials; and on the tiny model a parent Stage 2 dev and test pass read by both commands (dev freezes, test once)."""

from __future__ import annotations

import json
import zipfile

import pytest
import yaml

from data_fixtures import REPO
from saeselect.runner import execute
from saeselect.stages import equal_size as E
from saeselect.stages import integrated_gradients as G
from saeselect.stages import selection as S2

CFG = {"m2_min_full_gain": 1.0, "analysis": {"sesoi": {"M2": 0.05}, "bootstrap": {"n_resamples": 400, "level": 0.95, "tost_level": 0.90}}}


def _rows(diffs: list[float]) -> list[dict]:
    return [{"pair": f"p{i}", "relation": "R", "v": d} for i, d in enumerate(diffs)]


def test_family_test_and_correction():
    big = E.family_test(_rows([0.3, 0.32, 0.28, 0.31, 0.29, 0.30]), lambda r: r["v"], sesoi=0.05, cfg=CFG, seed=1, sign=1)
    null = E.family_test(_rows([0.001, -0.002, 0.0, 0.002, -0.001, 0.0]), lambda r: r["v"], sesoi=0.05, cfg=CFG, seed=2, sign=1)
    assert big["practically_better"] and null["equivalent"] and big["p_margin"] < 0.025 and null["p_tost"] < 0.05
    fam = {"big": big, "null": null}
    E.correct_family(fam, holm_alpha=0.05, margin_alpha=0.025, tost_alpha=0.05)
    assert fam["big"]["practically_better_adjusted"] and fam["null"]["equivalent_adjusted"] and "p_holm" in fam["big"]
    assert E.family_test(_rows([0.1]), lambda r: r["v"], sesoi=0.05, cfg=CFG, seed=3, sign=1) is None


def _trial(pair: str, f_jl: float, f_atp: float, cell=(12, "concept")) -> dict:
    return {"pair": pair, "relation": "R", "layer": cell[0], "site": cell[1], "full_gain": 2.0,
            "fixed": {"JL-OUT": {"F": f_jl}, "ATP": {"F": f_atp}}}


def test_reproduction_against_the_decomposition_analysis():
    rows = [_trial("a", 0.5, 0.3), _trial("b", 0.4, 0.4)]  # ATP - JL-OUT per pair: -0.2, 0.0; mean -0.1
    decomp = {"runs": {"k": {"decomposition": {"12/concept": {"ATP - JL-OUT": {"F": {"estimate": -0.1}}}}}}}
    assert E.reproduction(rows, CFG, decomp, "k", 1e-6) == []
    decomp["runs"]["k"]["decomposition"]["12/concept"]["ATP - JL-OUT"]["F"]["estimate"] = -0.11
    assert len(E.reproduction(rows, CFG, decomp, "k", 1e-6)) == 1


def test_derived_predictions_take_the_development_sign():
    a = {"family": {"x": {"estimate": -0.2}, "y": {"estimate": 0.0}}, "contrasts": {"z": {"estimate": 0.3}, "w": None}}
    assert E.derive_predictions(a) == {"x": -1, "y": 1, "z": 1}


def test_check_family_refuses_an_undeclared_member():
    parents = [{"key": "k", "frozen_protocol": {"eligible_cells": ["12/concept"]}}]
    cfg = {"contrasts": [["JL-OUT", "ATP"]], "fractions": [0.5, 1.0],
           "family": [{"parent": "k", "cell": "12/concept", "contrast": "JL-OUT - ATP", "fraction": 1.0, "quantity": "F"}]}
    E.check_family(cfg, parents)
    cfg["family"][0]["cell"] = "24/concept"
    with pytest.raises(Exception):
        E.check_family(cfg, parents)


@pytest.mark.integration
def test_equal_size_and_ig_dev_freeze_and_test_once(tmp_path, git_repo):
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
    parent = {"key": "tiny", "frozen": str(frozen), "dev_run": str(dev), "test_run": str(test)}

    # the equal-size test
    eq_cfg = yaml.safe_load((REPO / "configs/extensions/equal_size.yaml").read_text(encoding="utf-8"))
    eq_cfg.update(parents={name: [parent]}, decomposition_report=None, min_active=1,
               family=[{"parent": "tiny", "cell": cell, "contrast": "JL-OUT - ATP", "fraction": 1.0, "quantity": q} for q in ("F", "N")])
    cfg = tmp_path / "equal_size.yaml"
    cfg.write_text(yaml.safe_dump(eq_cfg), encoding="utf-8")
    lines: list[str] = []
    d_eq = tmp_path / "runs" / "equal-size-dev"
    code = execute("equal-size", {"config": str(cfg), "phase": "dev", "out": str(d_eq), "device": "cpu"}, E.run, printer=lines.append, repo_root=git_repo)
    err = (d_eq / "error.txt").read_text(encoding="utf-8") if (d_eq / "error.txt").exists() else ""
    assert code == 0 and "FROZEN_AWAITING_APPROVAL" in lines[-1], (d_eq / "SUMMARY.md").read_text(encoding="utf-8") + err
    fp = json.loads((d_eq / "frozen_protocol.json").read_text(encoding="utf-8"))
    assert fp["predictions"] and set(fp["predictions"].values()) <= {1, -1}
    with zipfile.ZipFile(d_eq / "results.zip") as z:
        row = next(json.loads(x) for x in z.read("trials.jsonl").decode().splitlines() if json.loads(x)["contrasts"].get("JL-OUT - ATP"))
    s = row["contrasts"]["JL-OUT - ATP"]["scaled"]["1.0"]
    assert len(s["ATP"]["single_margins"]) == len(s["ATP"]["single_features"]) and "cos_full" in row["contrasts"]["JL-OUT - ATP"]["covariates"]["ATP"]
    t_eq = tmp_path / "runs" / "equal-size-test"
    code = execute("equal-size", {"config": str(cfg), "phase": "test", "frozen": str(d_eq / "frozen_protocol.json"), "out": str(t_eq), "device": "cpu"},
                   E.run, printer=lambda _: None, repo_root=git_repo)
    assert code == 0, (t_eq / "SUMMARY.md").read_text(encoding="utf-8")
    fam = json.loads((t_eq / "report.json").read_text(encoding="utf-8"))["analysis"]["family"]
    assert len(fam) == 2 and all(v is None or "p_margin_holm" in v for v in fam.values())

    # the integrated-gradients run
    ig_cfg = yaml.safe_load((REPO / "configs/extensions/integrated_gradients.yaml").read_text(encoding="utf-8"))
    ig_cfg.update(parents={name: [parent]}, ig_steps=4)
    cfg_ig = tmp_path / "integrated_gradients.yaml"
    cfg_ig.write_text(yaml.safe_dump(ig_cfg), encoding="utf-8")
    lines = []
    d_ig = tmp_path / "runs" / "integrated-gradients-dev"
    code = execute("integrated-gradients", {"config": str(cfg_ig), "model": str(model), "phase": "dev", "out": str(d_ig), "device": "cpu"}, G.run,
                   printer=lines.append, repo_root=git_repo)
    err = (d_ig / "error.txt").read_text(encoding="utf-8") if (d_ig / "error.txt").exists() else ""
    assert code == 0 and "FROZEN_AWAITING_APPROVAL" in lines[-1], (d_ig / "SUMMARY.md").read_text(encoding="utf-8") + err
    rep = json.loads((d_ig / "report.json").read_text(encoding="utf-8"))
    assert rep["atp_parity_max"] < 1e-6 and not rep["parity_excluded"] and rep["toolkit_choices"]["tiny"]
    assert any("toolkit" in k for k in rep["analysis"]["family"])
    t_ig = tmp_path / "runs" / "integrated-gradients-test"
    code = execute("integrated-gradients", {"config": str(cfg_ig), "phase": "test", "frozen": str(d_ig / "frozen_protocol.json"), "out": str(t_ig), "device": "cpu"},
                   G.run, printer=lambda _: None, repo_root=git_repo)
    assert code == 0, (t_ig / "SUMMARY.md").read_text(encoding="utf-8")
