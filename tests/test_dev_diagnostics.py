"""Tests for development-selection diagnostics for toolkit contrasts."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from saeselect.analysis.dev_diagnostics import _aggregate, diagnose_toolkit
from saeselect.cli import main
from saeselect.provenance import GateFailed


def _row(rel: str, pair: str, cell: str, scores: dict[str, float]) -> dict:
    return {"relation": rel, "pair": pair, "cell": cell, "scores": scores}


def test_diagnose_toolkit_metrics_and_reproduction_guard():
    dev = [
        _row("R1", "p1", "12/concept", {"NORM": 0.40, "ATP": 0.30, "MID": 0.70, "JL-OUT": 0.50}),
        _row("R1", "p2", "12/concept", {"NORM": 0.42, "ATP": 0.32, "MID": 0.68, "JL-OUT": 0.48}),
        _row("R1", "p1", "24/concept", {"NORM": 0.20, "ATP": 0.25, "MID": 0.24, "JL-OUT": 0.26}),
    ]
    test = [
        _row("R1", "q1", "12/concept", {"NORM": 0.41, "ATP": 0.29, "MID": 0.72, "JL-OUT": 0.49}),
        _row("R1", "q2", "12/concept", {"NORM": 0.39, "ATP": 0.31, "MID": 0.68, "JL-OUT": 0.51}),
        # On 24/concept test, MID beats JL-OUT so dev argmax (JL-OUT) has positive regret
        _row("R1", "q1", "24/concept", {"NORM": 0.20, "ATP": 0.22, "MID": 0.30, "JL-OUT": 0.24}),
    ]
    stored = {
        "R1": {
            "12/concept": {"base": "MID", "with_jl": "MID"},
            "24/concept": {"base": "ATP", "with_jl": "JL-OUT"},
        }
    }
    cells, mismatches = diagnose_toolkit(
        dev, test, base=["NORM", "ATP", "MID"], with_jl=["NORM", "ATP", "MID", "JL-OUT"],
        margin=0.05, stored_choices=stored, label="test",
    )
    assert mismatches == []
    assert len(cells) == 2
    c12, c24 = cells[0], cells[1]
    assert c12["dev_argmax_with_jl"] == "MID"
    assert c12["test_argmax_with_jl"] == "MID"
    assert c12["dev_eq_test_with_jl"] is True
    assert c12["dev_regret_with_jl"] == pytest.approx(0.0)
    assert c12["jl_gap_to_best_test"] == pytest.approx(0.50 - 0.70)
    assert c12["jl_beats_base_on_test"] is False

    assert c24["dev_argmax_with_jl"] == "JL-OUT"
    assert c24["test_argmax_with_jl"] == "MID"
    assert c24["dev_eq_test_with_jl"] is False
    assert c24["dev_regret_with_jl"] == pytest.approx(0.30 - 0.24)
    assert c24["jl_oracle_gain_on_test"] == pytest.approx(0.24 - 0.22)

    agg = _aggregate(cells)
    assert agg["n_relation_cells"] == 2
    assert agg["jl_chosen_on_dev"] == 1
    assert agg["jl_chosen_on_test"] == 0
    assert agg["dev_eq_test_with_jl_count"] == 1

    # Reproduction guard catches mismatch
    bad_stored = {"R1": {"12/concept": {"base": "NORM", "with_jl": "MID"}, "24/concept": {"base": "ATP", "with_jl": "JL-OUT"}}}
    _, mis = diagnose_toolkit(dev, test, base=["NORM", "ATP", "MID"], with_jl=["NORM", "ATP", "MID", "JL-OUT"],
                              margin=0.05, stored_choices=bad_stored, label="bad")
    assert len(mis) == 1


def _write_zip(path: Path, rows: list[dict]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path / "results.zip", "w") as z:
        z.writestr("trials.jsonl", "".join(json.dumps(r) + "\n" for r in rows))


def test_reanalyze_a51_end_to_end(tmp_path: Path):
    # Minimal synthetic parent + integrated-gradients + midpoint + portable-edit archives
    p_dev = tmp_path / "p_dev"
    p_test = tmp_path / "p_test"
    p_dev.mkdir()
    p_test.mkdir()
    frozen = {
        "primary_k": 4,
        "protocol_hash": "abc123",
        "config_resolved": {"m2_min_full_gain": 1.0, "analysis": {"sesoi": {"M2": 0.05}}},
    }
    (p_dev / "frozen_protocol.json").write_text(json.dumps(frozen), encoding="utf-8")

    def parent_row(trial: str, pair: str, norm_f: float, ll_f: float, jl_f: float, atp_f: float) -> dict:
        return {
            "trial": trial, "relation": "R1", "pair": pair, "layer": 12, "site": "concept", "full_gain": 5.0,
            "sets": {
                "NORM": {"4": {"F": norm_f}},
                "LL-OUT": {"4": {"F": ll_f}},
                "JL-OUT": {"4": {"F": jl_f}},
                "ATP": {"4": {"F": atp_f}},
            },
        }

    _write_zip(p_dev, [parent_row("t1", "p1", 0.4, 0.3, 0.5, 0.35)])
    _write_zip(p_test, [parent_row("q1", "q1", 0.42, 0.31, 0.48, 0.33)])
    (p_dev / "protocol.json").write_text(json.dumps({"phase": "dev"}), encoding="utf-8")
    (p_test / "protocol.json").write_text(json.dumps({"phase": "test"}), encoding="utf-8")
    (p_dev / "report.json").write_text(json.dumps({"phase": "dev"}), encoding="utf-8")
    (p_test / "report.json").write_text(json.dumps({"phase": "test"}), encoding="utf-8")
    (p_dev / "SUMMARY.md").write_text("ok\n", encoding="utf-8")
    (p_test / "SUMMARY.md").write_text("ok\n", encoding="utf-8")

    # integrated-gradients
    a47_dev, a47_test = tmp_path / "a47_dev", tmp_path / "a47_test"
    _write_zip(a47_dev, [{"parent": "m_r1", "trial": "t1", "relation": "R1", "pair": "p1", "layer": 12, "site": "concept",
                          "full_gain": 5.0, "ig": {"sets": {"4": {"F": 0.70}}}}])
    _write_zip(a47_test, [{"parent": "m_r1", "trial": "q1", "relation": "R1", "pair": "q1", "layer": 12, "site": "concept",
                           "full_gain": 5.0, "ig": {"sets": {"4": {"F": 0.72}}}}])
    (a47_test / "report.json").write_text(json.dumps({
        "toolkit_choices": {"m_r1": {"R1": {"12/concept": {"base": "IG", "with_jl": "IG"}}}},
    }), encoding="utf-8")

    # midpoint
    a49_dev, a49_test = tmp_path / "a49_dev", tmp_path / "a49_test"
    _write_zip(a49_dev, [{"parent": "m_r1", "trial": "t1", "relation": "R1", "pair": "p1", "layer": 12, "site": "concept",
                          "full_gain": 5.0, "mid": {"sets": {"4": {"F": 0.68}}}}])
    _write_zip(a49_test, [{"parent": "m_r1", "trial": "q1", "relation": "R1", "pair": "q1", "layer": 12, "site": "concept",
                           "full_gain": 5.0, "mid": {"sets": {"4": {"F": 0.69}}}}])
    (a49_test / "report.json").write_text(json.dumps({
        "toolkit_choices": {
            "m_r1": {
                "one_gradient": {"R1": {"12/concept": {"base": "MID", "with_jl": "MID"}}},
                "no_gradient": {"R1": {"12/concept": {"base": "NORM", "with_jl": "JL-OUT"}}},
            }
        },
    }), encoding="utf-8")

    # portable-edit
    a50_dev, a50_test = tmp_path / "a50_dev", tmp_path / "a50_test"
    _write_zip(a50_dev, [{"parent": "m_r1", "trial": "t1", "relation": "R1", "pair": "p1", "layer": 12, "site": "concept",
                          "full_gain": 5.0, "m_clean": -5.0,
                          "portable": {k: {"4": {"margin": m}} for k, m in [("NORM", -1.0), ("LL-OUT", -2.0), ("JL-OUT", 0.0), ("ATP", -1.5), ("MID", 2.0)]}}])
    _write_zip(a50_test, [{"parent": "m_r1", "trial": "q1", "relation": "R1", "pair": "q1", "layer": 12, "site": "concept",
                           "full_gain": 5.0, "m_clean": -5.0,
                           "portable": {k: {"4": {"margin": m}} for k, m in [("NORM", -1.2), ("LL-OUT", -2.1), ("JL-OUT", 0.2), ("ATP", -1.6), ("MID", 2.1)]}}])
    (a50_test / "report.json").write_text(json.dumps({
        "margin_gain_sesoi": {"m_r1": 1.0},
        "toolkit_choices": {
            "m_r1": {
                "one_gradient": {"R1": {"12/concept": {"base": "MID", "with_jl": "MID"}}},
                "no_gradient": {"R1": {"12/concept": {"base": "NORM", "with_jl": "JL-OUT"}}},
            }
        },
    }), encoding="utf-8")

    cfg_path = tmp_path / "a51.yaml"
    cfg_path.write_text(json.dumps({
        "parents": {
            "m_r1": {"checkpoint": "m", "frozen": str(p_dev / "frozen_protocol.json"), "dev_run": str(p_dev), "test_run": str(p_test)},
        },
        "suites": {
            "a47": {"endpoint": "F", "signal_field": "ig", "signal_name": "IG",
                    "toolkits": {"with_ig": {"base": ["NORM", "ATP", "IG"], "with_jl": ["NORM", "ATP", "IG", "JL-OUT"]}},
                    "runs": {"m": {"dev": str(a47_dev), "test": str(a47_test)}}},
            "a49": {"endpoint": "F", "signal_field": "mid", "signal_name": "MID",
                    "toolkits": {
                        "one_gradient": {"base": ["NORM", "ATP", "MID"], "with_jl": ["NORM", "ATP", "MID", "JL-OUT"]},
                        "no_gradient": {"base": ["NORM", "LL-OUT"], "with_jl": ["NORM", "LL-OUT", "JL-OUT"]},
                    },
                    "runs": {"m": {"dev": str(a49_dev), "test": str(a49_test)}}},
            "a50": {"endpoint": "G",
                    "toolkits": {
                        "one_gradient": {"base": ["NORM", "ATP", "MID"], "with_jl": ["NORM", "ATP", "MID", "JL-OUT"]},
                        "no_gradient": {"base": ["NORM", "LL-OUT"], "with_jl": ["NORM", "LL-OUT", "JL-OUT"]},
                    },
                    "runs": {"m": {"dev": str(a50_dev), "test": str(a50_test)}}},
        },
    }), encoding="utf-8")

    out_dir = tmp_path / "out_a51"
    rc = main(["dev-diagnostics", "--config", str(cfg_path), "--out", str(out_dir)])
    assert rc == 0
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep["suites"]["a47"]["tiers"]["with_ig"]["overall"]["dev_eq_test_with_jl_count"] == 1
    assert rep["suites"]["a49"]["tiers"]["no_gradient"]["overall"]["jl_chosen_on_dev"] == 1
    assert rep["suites"]["a50"]["tiers"]["no_gradient"]["overall"]["jl_beats_base_by_margin_on_test_count"] == 1
    assert (out_dir / "SUMMARY.md").exists()
