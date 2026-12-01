"""Unit and end-to-end tests for off-target gradient and compositional path geometry diagnostics."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import torch
import yaml

from saeselect.cli import main
from saeselect.models import load_model
from saeselect.readout import AnswerSets
from saeselect.stages import compositional as COMP
from saeselect.stages import selection as S2
from saeselect.stages.diagnostics_ext import _cosine, _mid_concentration, _pair_ci
from saeselect.tasks.records import TaskRecord


def test_diagnostics_ext_helpers_and_config():
    cfg = yaml.safe_load(open("configs/extensions/diagnostics_ext.yaml", encoding="utf-8").read())
    assert len(cfg["offtarget_targets"]) == 3
    assert len(cfg["comp_targets"]) == 4

    alphas = [i / 16 for i in range(17)]
    derivs_sharp = [1.0 if abs(a - 0.5) < 1e-9 else 0.0 for a in alphas]
    assert abs(_mid_concentration(alphas, derivs_sharp) - 1.0) < 1e-9
    derivs_flat = [1.0] * 17
    assert abs(_mid_concentration(alphas, derivs_flat) - (5.0 / 17.0)) < 1e-9

    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([1.0, 1.0, 0.0])
    assert abs(_cosine(a, b) - (1.0 / (2.0 ** 0.5))) < 1e-6

    rows = [{"relation": "R1", "pair": f"p{i}", "val": float(i)} for i in range(6)]
    ci = _pair_ci(rows, lambda r: r["val"], n_resamples=200, seed=1)
    assert ci is not None and ci["n_pairs"] == 6 and ci["ci95"][0] <= ci["estimate"] <= ci["ci95"][1]


def _make_fake_s0(tmp_path: Path, layer: int) -> Path:
    s0_dir = tmp_path / "s0"
    s0_dir.mkdir(parents=True, exist_ok=True)
    (s0_dir / "stage0_decisions.json").write_text(json.dumps({
        "precision_mode": "bf16", "causal_mode": "bf16", "gradient_mode": "bf16",
        "backward": "standard", "batching_allowed": False, "suffix_caching_allowed": False,
        "batch_size": 2,
        "sae": {str(layer): {"width": 128, "l0": "medium"}},
    }), encoding="utf-8")
    return s0_dir


def test_diagnostics_ext_end_to_end(tmp_path, monkeypatch):
    """End-to-end CPU test on tiny_gemma3_test exercising both offtarget-gradients and compositional-mechanism."""
    model_cfg = yaml.safe_load(open("configs/models/tiny_gemma3_test.yaml", encoding="utf-8").read())
    layer = 1
    s0_dir = _make_fake_s0(tmp_path, layer)
    handle = load_model(model_cfg, device="cpu")
    assert handle.head.vocab_size >= 16

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    records = []
    fake_trials = []
    comp_trials = []
    for i in range(2):
        rec_src = TaskRecord(
            id=f"s{i}", family="R1", split="test", template_id="T1", cluster_id=f"p{i}",
            matched_group_id=f"g{i}", role="source", prompt=f"aa b{i} cc dd", prompt_format="raw",
            attribute_spans=[[3, 5]],
            answer_sets={"A_plus": {"ids": [10], "strings": ["x"]}, "A_minus": {"ids": [11], "strings": ["y"]}},
            meta={"n_tokens": 5, "readout_position": 4, "concept_positions": [2]},
        )
        rec_don = TaskRecord(
            id=f"d{i}", family="R1", split="test", template_id="T1", cluster_id=f"p{i}",
            matched_group_id=f"g{i}", role="donor", prompt=f"aa e{i} cc dd", prompt_format="raw",
            attribute_spans=[[3, 5]],
            answer_sets={"A_plus": {"ids": [10], "strings": ["x"]}, "A_minus": {"ids": [11], "strings": ["y"]}},
            meta={"n_tokens": 5, "readout_position": 4, "concept_positions": [2]},
        )
        records.extend([rec_src, rec_don])
        fake_trials.append(S2.Trial(
            key=f"R1:p{i}:T1:fwd", relation="R1", pair=f"p{i}", template="T1", direction="fwd",
            source=rec_src, donor=rec_don, answers=AnswerSets(plus=(10,), minus=(11,)),
        ))
        comp_trials.append(COMP.CompTrial(
            key=f"R8:p{i}:T1:fwd", relation="R8_num_comp", pair=f"p{i}", template="T1", direction="fwd",
            src_ids=[1, 2 + i, 3, 4], don_ids=[1, 6 + i, 3, 4],
            concept_positions=[1], readout_position=3,
            answers=AnswerSets(plus=(10,), minus=(11,)),
            src_answer="y", don_answer="x",
        ))

    parent_dir = tmp_path / "s2_parent"
    parent_dir.mkdir()
    (parent_dir / "SUMMARY.md").write_text("# stub\n", encoding="utf-8")
    (parent_dir / "protocol.json").write_text(json.dumps({"phase": "test"}), encoding="utf-8")
    (parent_dir / "report.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
    parent_rows = [
        {
            "trial": t.key, "relation": "R1", "pair": t.pair, "template": "T1", "direction": "fwd",
            "layer": layer, "site": "concept", "full_gain": 5.0,
            "m": {"clean": -1.0, "donor": 4.0, "FULL": 4.0},
            "sets": {s: {"2": {"active": [0, 1], "F": None}} for s in ("NORM", "JL-OUT", "ATP", "ORACLE")},
        }
        for t in fake_trials
    ]
    with zipfile.ZipFile(parent_dir / "results.zip", "w") as z:
        z.writestr("trials.jsonl", "".join(json.dumps(r) + "\n" for r in parent_rows))

    ig_zip = tmp_path / "ig.zip"
    mid_zip = tmp_path / "mid.zip"
    with zipfile.ZipFile(ig_zip, "w") as z:
        z.writestr("trials.jsonl", "".join(json.dumps({"parent": "tiny_r1", "trial": t.key, "layer": layer, "site": "concept", "ig": {"sets": {"2": {"active": [0, 1]}}}}) + "\n" for t in fake_trials))
    with zipfile.ZipFile(mid_zip, "w") as z:
        z.writestr("trials.jsonl", "".join(json.dumps({"parent": "tiny_r1", "trial": t.key, "layer": layer, "site": "concept", "mid": {"sets": {"2": {"active": [0, 1]}}}}) + "\n" for t in fake_trials))

    frozen_path = tmp_path / "frozen.json"
    frozen_path.write_text(json.dumps({
        "model": model_cfg, "stage0_run": str(s0_dir), "primary_k": 2, "relations": ["R1"],
        "config_resolved": {"data_dir": str(data_dir), "m2_min_full_gain": -100.0, "parity_probe": {"max_abs_margin_diff": 1.0}},
    }), encoding="utf-8")

    comp_dir = tmp_path / "comp_test"
    comp_dir.mkdir()
    comp_rows = [
        {
            "trial": t.key, "relation": "R8_num_comp", "pair": t.pair, "template": "T1", "direction": "fwd",
            "layer": layer, "site": "concept", "full_gain": 5.0,
            "sets": {s: {"2": {"selected": [0, 1]}} for s in ("MID", "IG", "ATP", "JL-OUT")},
        }
        for t in comp_trials
    ]
    with zipfile.ZipFile(comp_dir / "results.zip", "w") as z:
        z.writestr("trials.jsonl", "".join(json.dumps(r) + "\n" for r in comp_rows))
    comp_frozen = tmp_path / "comp_frozen.json"
    comp_frozen.write_text(json.dumps({
        "model": model_cfg, "primary_k": 2,
        "config": {"stage0_runs": {model_cfg["name"]: str(s0_dir)}, "m2_min_full_gain": -100.0},
    }), encoding="utf-8")

    monkeypatch.setattr(S2, "_load", lambda d, fam, split: ({}, records))
    monkeypatch.setattr(S2, "build_trials", lambda recs, fam: fake_trials)
    monkeypatch.setattr(COMP, "build_compositional_trials", lambda tok, cfg, phase: {"R8_num_comp": comp_trials})

    class _DummyTok:
        bos_token_id = 1

        def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
            words = text.split()
            ids = [1] + [2 + (sum(ord(c) for c in w) % 20) for w in words]
            out = {"input_ids": ids}
            if return_offsets_mapping:
                offs = [(0, 0)]
                pos = 0
                for w in words:
                    s = text.index(w, pos)
                    offs.append((s, s + len(w)))
                    pos = s + len(w)
                out["offset_mapping"] = offs
            return out

    from saeselect.stages import diagnostics_ext as DEXT
    orig_load = DEXT.load_model
    def _load_with_tok(mcfg, device="cpu"):
        h = orig_load(mcfg, device=device)
        h.tokenizer = _DummyTok()
        return h
    monkeypatch.setattr(DEXT, "load_model", _load_with_tok)

    cfg = {
        "seed": 1, "n_pairs": 2, "n_steps": 4,
        "set_alphas": [0.0, 0.5, 1.0], "bootstrap_resamples": 50,
        "offtarget_selectors": ["NORM", "JL-OUT", "ATP", "MID", "IG", "ORACLE"],
        "comp_selectors": ["MID", "IG", "ATP", "JL-OUT"],
        "offtarget_targets": [{
            "key": "tiny_r1", "parent": str(parent_dir), "frozen": str(frozen_path),
            "ig_zip": str(ig_zip), "mid_zip": str(mid_zip),
        }],
        "comp_targets": [{
            "key": "tiny_R8", "model": "configs/models/tiny_gemma3_test.yaml",
            "comp_frozen": str(comp_frozen), "comp_test": str(comp_dir),
            "relation": "R8_num_comp", "cell": f"{layer}/concept",
        }],
    }
    cfg_path = tmp_path / "diag_ext_test.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out_ot = tmp_path / "out_ot"
    assert main(["offtarget-gradients", "--config", str(cfg_path), "--out", str(out_ot), "--device", "cpu"]) == 0
    rep_ot = json.loads((out_ot / "report.json").read_text(encoding="utf-8"))
    assert rep_ot["status"] in ("PASS", "PASS_WITH_FLAGS")
    ot_s = rep_ot["summaries"]["tiny_r1"]
    assert ot_s["n_trials"] == 2
    assert ot_s["means"]["MID"]["O1"] is not None
    assert ot_s["means"]["IG"]["O1"] is not None
    assert ot_s["contrasts"]["MID - ATP (O1)"] is not None

    out_cm = tmp_path / "out_cm"
    assert main(["compositional-mechanism", "--config", str(cfg_path), "--out", str(out_cm), "--device", "cpu"]) == 0
    rep_cm = json.loads((out_cm / "report.json").read_text(encoding="utf-8"))
    assert rep_cm["status"] in ("PASS", "PASS_WITH_FLAGS")
    cm_s = rep_cm["summaries"]["tiny_R8"]
    assert cm_s["n_trials"] == 2
    assert cm_s["median_cos_mid_ig"] is not None
    assert "MID" in cm_s["set_trajs"] and "IG" in cm_s["set_trajs"]
