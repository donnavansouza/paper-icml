"""Tests for generation-gradients (external selector generation) and Step A (IG/MID figure augmentation)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from saeselect.analysis.figures import _augment_rows
from saeselect.stages.generation import _load_external_sets, analyze


def _write_zip(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("trials.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_load_external_sets_and_missing_condition_analyze(tmp_path: Path):
    zpath = _write_zip(tmp_path / "a47.zip", [
        {"parent": "m_r1", "trial": "t1", "layer": 12, "site": "concept",
         "ig": {"sets": {"4": {"active": [1, 2], "margin": 3.5, "F": 0.7}}}},
        {"parent": "other", "trial": "t1", "layer": 12, "site": "concept",
         "ig": {"sets": {"4": {"active": [9], "margin": 0.1, "F": 0.1}}}},
    ])
    cfg = {"external_selectors": {"IG": {"field": "ig", "runs": {"m": {"test": str(zpath), "parent": "m_r1"}}}}}
    ext = _load_external_sets(cfg, "m", "test", 4)
    assert ("t1", "12/concept") in ext["IG"]
    assert ext["IG"][("t1", "12/concept")]["margin"] == 3.5

    # analyze handles missing condition gracefully on a skipped trial
    pcfg = {"m2_min_full_gain": 1.0, "analysis": {"bootstrap": {"n_resamples": 20, "level": 0.95}}}
    rows = [
        {"pair": "p1", "relation": "R1", "layer": 12, "site": "concept", "full_gain": 5.0,
         "conditions": {"IG": {"margin": 2.0, "outcome": "donor"}}},
        {"pair": "p2", "relation": "R1", "layer": 12, "site": "concept", "full_gain": 5.0,
         "conditions": {}},
        {"pair": "p3", "relation": "R1", "layer": 12, "site": "concept", "full_gain": 5.0,
         "conditions": {"IG": {"margin": -1.0, "outcome": "source"}}},
    ]
    out = analyze(rows, pcfg, ["IG"], seed=42)
    assert out["pooled"]["IG"]["donor"]["estimate"] == 0.5
    assert out["pooled"]["IG"]["agreement"] == 1.0


def test_augment_rows_injects_ig_and_mid(tmp_path: Path):
    from saeselect.analysis.figures import superadditivity_data

    ig_zip = _write_zip(tmp_path / "ig.zip", [
        {"parent": "m_r1", "trial": "t1", "layer": 12, "site": "concept",
         "ig": {"M1": 0.31, "sets": {"4": {"active": [1, 2], "F": 0.72}}}},
    ])
    rows = [{"trial": "t1", "layer": 12, "site": "concept", "full_gain": 5.0,
             "effects": {"1": 0.5, "2": 0.25}, "sets": {"ATP": {}}, "metrics": {"ATP": {"M1": 0.65}}}]
    _augment_rows(rows, {"IG": {"zip": str(ig_zip), "parent": "m_r1", "field": "ig"}})
    assert rows[0]["sets"]["IG"]["4"]["F"] == 0.72
    assert rows[0]["metrics"]["IG"]["M1"] == 0.31
    sup = superadditivity_data(rows, {"m2_min_full_gain": 1.0}, cell="12/concept", k=4, selectors=["IG"])
    assert sup["selectors"]["IG"]["trials"] == 1
    assert sup["selectors"]["IG"]["median_x"] == 0.75 / 5.0
