"""The portable edit: support-mean coefficients, an edit that never reads the evaluation donor, the outcome rule and the declared readings on fabricated
inputs; and on the tiny model a parent Stage 2 pass and `portable-edit` (dev freezes, test runs once)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import yaml

from data_fixtures import REPO
from saeselect.hooks import EditSpec
from saeselect.patching import PatchEvaluator, as_ids
from saeselect.provenance import EngineeringFailed
from saeselect.readout import AnswerSets
from saeselect.runner import execute
from saeselect.stages import portable_edit as P
from saeselect.stages import selection as S2


def _support(col: dict[int, int], da: list[list[float]], template: str = "T2") -> NS:
    x = torch.tensor(da)
    return NS(col=col, da=x, t=NS(key=f"k{template}", template=template))


def test_coefficients_are_the_signed_mean_over_all_support_prompts():
    a = _support({7: 0, 9: 1}, [[2.0, 1.0], [0.0, -3.0]])
    b = _support({9: 0, 11: 1}, [[-1.0, 4.0], [1.0, 0.0]])
    got = P.support_coefficients([a, b], [7, 9, 11, 13])
    want = torch.tensor([[1.0, 0.0, 2.0, 0.0], [0.0, -1.0, 0.0, 0.0]])  # 9 cancels at the first position; 13 is in neither pool
    assert torch.equal(got, want)


def test_set_delta_is_coefficients_times_decoder_rows():
    W = torch.arange(12.0).reshape(4, 3)  # features 0 to 3
    coef = torch.tensor([[1.0, 2.0], [0.0, -1.0]])  # features 1 and 3
    got = P.set_deltas(coef, [1, 3], W, [(1,), (1, 3)])
    assert torch.equal(got[0], coef[:, [0]] @ W[[1]]) and torch.equal(got[1], coef @ W[[1, 3]])
    assert P.set_deltas(coef, [1, 3], W, []) == []


class _Poison:
    def __getattr__(self, name):
        raise AssertionError(f"the evaluation donor was read ({name})")


def test_the_portable_edit_never_reads_the_evaluation_donor(tiny_model, input_ids):
    answers = AnswerSets(plus=(5,), minus=(7,))
    ids = input_ids[0].tolist()
    source = NS(meta={"readout_position": len(ids) - 1})

    class Cache:
        def get(self, record):
            assert record is source
            return {"ids": ids, "sites": {"concept": [3, 4]}}

    t = NS(source=source, donor=_Poison(), answers=answers)
    target = P.Target(tiny_model, Cache(), t, "concept", causal="fp32_full", strategy="serial", batch_size=1)

    g = torch.Generator().manual_seed(1)
    W_dec = torch.randn(6, tiny_model.d_model, generator=g)
    da = torch.randn(2, 2, generator=g)
    sup = NS(col={1: 0, 4: 1}, da=da, W=W_dec[[1, 4]], full=torch.randn(2, tiny_model.d_model, generator=g), positions=[2, 3], ids=ids,
             t=NS(key="s", template="T2"))
    got = P.portable_margins(target, [sup], {"A": {"2": [4, 1]}, "B": {"2": [1, 4]}, "C": {"2": []}}, W_dec, 2, m_clean=-1.5)
    sets, refs = got["sets"], got["references"]

    assert got["n_forward"] == 3 and got["serial_diff"] is None and got["check_margin"] is None  # one distinct set, two references, a serial strategy
    assert sets["A"]["2"] == sets["B"]["2"] and sets["C"]["2"] == {"margin": -1.5, "norms": [0.0, 0.0]}
    ev = PatchEvaluator(tiny_model, as_ids(ids, tiny_model.device), answers, readout=len(ids) - 1, mode="fp32_full")
    by_hand = ev.evaluate([[EditSpec(layer=2, positions=[3, 4], delta=da @ W_dec[[1, 4]])], [EditSpec(layer=2, positions=[3, 4], delta=sup.full)]])
    assert sets["A"]["2"]["margin"] == pytest.approx(by_hand[0].margin, abs=1e-5)
    assert refs["PORT-RES"]["margin"] == pytest.approx(by_hand[1].margin, abs=1e-5)
    assert refs["PORT-SAE-ALL"]["margin"] == pytest.approx(by_hand[0].margin, abs=1e-5)  # the pool is the two features

    # The parity check's edit runs in the same batch and changes nothing else; batched margins are compared with serial ones.
    batched = P.Target(tiny_model, Cache(), t, "concept", causal="fp32_full", strategy="batched", batch_size=2)
    again = P.portable_margins(batched, [sup], {"A": {"2": [4, 1]}}, W_dec, 2, m_clean=-1.5, check=sup.full, n_serial=4)
    assert again["n_forward"] == 4 + 3  # the set, two references and the check; the three portable edits again serially
    assert again["check_margin"] == pytest.approx(by_hand[1].margin, abs=1e-5)
    assert again["sets"]["A"]["2"]["margin"] == pytest.approx(by_hand[0].margin, abs=1e-5) and again["serial_diff"] < 1e-4

    bad = NS(**{**vars(sup), "da": da * float("nan")})
    with pytest.raises(EngineeringFailed, match="non-finite"):
        P.portable_margins(target, [bad], {"A": {"2": [4, 1]}}, W_dec, 2, m_clean=-1.5)


@pytest.mark.parametrize("site, sup_ids, positions, template, ok", [
    ("concept", [9, 8, 1, 2, 7], [2, 3], "T2", True),
    ("concept", [9, 8, 1, 3, 7], [2, 3], "T2", False),  # another token at an aligned position
    ("concept", [9, 8, 1, 2, 7], [2], "T2", False),  # another span length
    ("concept", [9, 8, 1, 2, 7], [2, 3], "T1", False),  # the evaluation template itself
    ("readout", [9, 8, 1, 2, 7], [4], "T2", True),  # a readout aligns by role
])
def test_alignment_gate(site, sup_ids, positions, template, ok):
    target = NS(ids=[5, 1, 2, 6], positions=[1, 2] if site == "concept" else [3])
    sup = NS(ids=sup_ids, positions=positions, t=NS(key="s", template=template))
    if ok:
        P.check_alignment(target, [sup], site, "trial", "T1")
    else:
        with pytest.raises(EngineeringFailed):
            P.check_alignment(target, [sup], site, "trial", "T1")


@pytest.mark.parametrize("m, m_clean, donor, source, switch, tie", [
    (3.0, -2.0, 1.0, 0.0, 1.0, 0.0),
    (-1.0, -2.0, 0.0, 1.0, 0.0, 0.0),
    (0.05, -2.0, 0.0, 0.0, 0.0, 1.0),  # a tie is never a switch
    (-0.05, -2.0, 0.0, 0.0, 0.0, 1.0),
    (3.0, 2.0, 1.0, 0.0, 0.0, 0.0),  # the donor answer wins, but the source answer did not win before the edit
    (3.0, -0.05, 1.0, 0.0, 0.0, 0.0),  # nor when the clean margin is a tie
])
def test_outcome_on_a_fixed_denominator(m, m_clean, donor, source, switch, tie):
    e = P.endpoints({"margin": m, "norms": [2.0, 3.0]}, m_clean=m_clean, m_full=m_clean + 4.0, tau=0.1, full_norm=6.0)
    assert (e["donor"], e["source"], e["switch"], e["tie"]) == (donor, source, switch, tie) and e["donor"] + e["source"] + e["tie"] == 1.0
    assert e["G"] == pytest.approx(m - m_clean) and e["F"] == pytest.approx((m - m_clean) / 4.0) and e["rho"] == pytest.approx(0.5)


def test_margin_is_the_share_of_the_median_full_gain():
    rows = {"p": [{"full_gain": g} for g in (2.0, 10.0, 40.0)], "q": [{"full_gain": 8.0}], "empty": []}
    assert P.gain_margins(rows, 0.05) == {"p": pytest.approx(0.5), "q": pytest.approx(0.4)}


def _v(**kw) -> dict:
    return {"worse_adjusted": False, "practically_better_adjusted": False, "equivalent_adjusted": False, **kw}


@pytest.mark.parametrize("contrast, efficacy, want", [
    (_v(practically_better_adjusted=True), _v(practically_better_adjusted=True), "extends"),
    (_v(practically_better_adjusted=True), _v(), "leads, without an established practically meaningful gain over clean"),
    (_v(equivalent_adjusted=True), _v(practically_better_adjusted=True), "no advantage beyond the margin"),
    (_v(worse_adjusted=True), _v(practically_better_adjusted=True), "reversed"),
    (_v(worse_adjusted=True, equivalent_adjusted=True), _v(practically_better_adjusted=True), "no advantage beyond the margin"),  # as the adjusted verdict
    (_v(), _v(practically_better_adjusted=True), "unresolved"),
    (None, _v(), "unresolved"),
    (_v(practically_better_adjusted=True), None, "unresolved"),
])
def test_extension_reading(contrast, efficacy, want):
    assert P.extension_reading(contrast, efficacy) == want


def test_toolkit_contrast_uses_the_frozen_choice_on_the_endpoint():
    r = {"relation": "R", "layer": 12, "site": "concept", "sets": {"A": {"4": {"G": 3.0, "F": 0.6}}, "B": {"4": {"G": 1.0, "F": 0.5}}}}
    choices = {"R": {"12/concept": {"with_jl": "A", "base": "B"}}}
    assert P.toolkit_of(choices, 4, "G")(r) == pytest.approx(2.0)
    assert P.toolkit_of(choices, 4, "F")(r) == pytest.approx(0.1)
    native = {**r, "native": {"A": {"4": {"G": 5.0}}, "B": {"4": {"G": 4.5}}}}
    assert P.toolkit_of(choices, 4, "G", "native")(native) == pytest.approx(0.5)
    assert P.toolkit_of({"R": {}}, 4, "G")(r) is None
    assert P.on_endpoint([r], "G")[0]["sets"]["A"]["4"] == {"F": 3.0}


def _stand_in_for_mid(run: Path, out: Path) -> None:
    """the midpoint run's archive for the tiny parent, with ATP's stored sets as MID: the MID - ATP contrast must then be exactly 0."""
    with zipfile.ZipFile(run / "results.zip") as z:
        rows = [json.loads(x) for x in z.read("trials.jsonl").decode().splitlines()]
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("trials.jsonl", "".join(json.dumps({"parent": "tiny", "trial": r["trial"], "layer": r["layer"], "site": r["site"], "mid": {
            "sets": {k: {"selected": e["selected"], "margin": e["margin"], "norms": e["norms"]} for k, e in r["sets"]["ATP"].items()}}}) + "\n" for r in rows))


@pytest.mark.integration
def test_portable_edit_dev_freezes_and_test_runs_once(tmp_path, git_repo, monkeypatch):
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
    pk = int(fp2["primary_k"])

    # A task without a Stage 0 tolerance: the development pass derives it and the test reads it from the frozen protocol.
    decisions = Path(fp2["stage0_run"]) / "stage0_decisions.json"
    s0 = json.loads(decisions.read_text(encoding="utf-8"))
    family = sorted(fp2["relations"])[0]
    del s0["tau_tie"][family]
    decisions.write_text(json.dumps(s0), encoding="utf-8")

    mid_dev, mid_test = tmp_path / "midpoint-dev.zip", tmp_path / "midpoint-test.zip"
    _stand_in_for_mid(dev, mid_dev)
    _stand_in_for_mid(test, mid_test)
    port_cfg = yaml.safe_load((REPO / "configs/extensions/portable_edit.yaml").read_text(encoding="utf-8"))
    port_cfg.update(parents={name: [{"key": "tiny", "frozen": str(frozen), "dev_run": str(dev), "test_run": str(test)}]},
               midpoint_results={name: {"dev": str(mid_dev), "test": str(mid_test)}})
    cfg = tmp_path / "portable_edit.yaml"
    cfg.write_text(yaml.safe_dump(port_cfg), encoding="utf-8")

    # The test floor admits every trial, and the tiny random model's full-patch gains can be negative, so the derived margin
    # is made positive here; real runs keep only gains of at least the M2 floor.
    derive = P.gain_margins
    monkeypatch.setattr(P, "gain_margins", lambda rows, share: {k: abs(v) or share for k, v in derive(rows, share).items()})
    lines: list[str] = []
    d = tmp_path / "runs" / "portable-edit-dev"
    code = execute("portable-edit", {"config": str(cfg), "model": str(model), "phase": "dev", "out": str(d), "device": "cpu"}, P.run, printer=lines.append,
                   repo_root=git_repo)
    err = (d / "error.txt").read_text(encoding="utf-8") if (d / "error.txt").exists() else ""
    assert code == 0 and "FROZEN_AWAITING_APPROVAL" in lines[-1], (d / "SUMMARY.md").read_text(encoding="utf-8") + err
    fp = json.loads((d / "frozen_protocol.json").read_text(encoding="utf-8"))
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    assert rep["mid_missing"] == 0 and rep["n_trials"] == rep["attempted"] > 0
    assert rep["native_parity_max"] < 0.01 and rep["serial_parity_max"] < 0.01 and rep["unprobed"] == 0
    assert set(fp["toolkit_choices"]["tiny"]) == {"one_gradient", "no_gradient"} and fp["margin_gain_sesoi"]["tiny"] > 0
    assert set(fp["tau_tie"]["tiny"]) == set(fp2["relations"]) and fp["tau_tie"]["tiny"][family] >= 0  # the whole map is frozen
    derived = json.loads((d / "derived.json").read_text(encoding="utf-8"))
    assert set(derived) == {"portable.margin_gain_sesoi", f"portable.tau_tie.{family}"}
    fam = rep["analysis"]["family"]
    assert len(fam) == 5 and all(v is None or "adjusted_verdict" in v for v in fam.values())
    assert sum("native edits" in k for k in rep["analysis"]["secondary"]) == 5
    assert set(rep["analysis"]["policies"]["tiny"]["all"]) >= {"clean", "PORT-SAE-ALL", "PORT-RES", "FULL", "MID"}
    tied = fam[f"tiny | MID - ATP (G at k = {pk})"]
    assert tied is None or tied["estimate"] == 0.0  # MID is ATP here
    assert set(rep["analysis"]["readings"]) == {"tiny | MID - ATP", "tiny | MID - JL-OUT", "tiny | MID over every compared signal"}
    with zipfile.ZipFile(d / "results.zip") as z:
        row = json.loads(z.read("trials.jsonl").decode().splitlines()[0])
    assert set(row["references"]) == {"PORT-SAE-ALL", "PORT-RES"} and set(row["portable"]) == {"MID", "NORM", "LL-OUT", "JL-OUT", "ATP", "PATCH"}
    assert row["portable"]["MID"] == row["portable"]["ATP"]

    t = tmp_path / "runs" / "portable-edit-test"
    code = execute("portable-edit", {"config": str(cfg), "phase": "test", "frozen": str(d / "frozen_protocol.json"), "out": str(t), "device": "cpu"}, P.run,
                   printer=lambda _: None, repo_root=git_repo)
    err = (t / "error.txt").read_text(encoding="utf-8") if (t / "error.txt").exists() else ""
    assert code == 0, (t / "SUMMARY.md").read_text(encoding="utf-8") + err
    rep_t = json.loads((t / "report.json").read_text(encoding="utf-8"))
    assert rep_t["margin_gain_sesoi"] == fp["margin_gain_sesoi"] and rep_t["tau_tie"] == fp["tau_tie"]
    assert rep_t["toolkit_choices"] == fp["toolkit_choices"]
