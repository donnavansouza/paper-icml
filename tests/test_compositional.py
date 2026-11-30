"""Tests for R7 IOI and R8 Numerical Comparison builder and alignment invariants."""

from __future__ import annotations

import yaml

from saeselect.stages.compositional import build_compositional_trials


class _DummyTokenizer:
    """Whitespace tokenizer where every word/number is a single token (tests alignment invariants)."""

    def __init__(self):
        self._vocab: dict[str, int] = {"<bos>": 0}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab)
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        toks = text.strip().split()
        ids = [self._id(t) for t in toks]
        return ([0] + ids) if add_special_tokens else ids


def test_build_compositional_trials_disjoint_and_aligned():
    cfg = yaml.safe_load(open("configs/extensions/compositional.yaml", encoding="utf-8").read())
    tok = _DummyTokenizer()
    dev = build_compositional_trials(tok, cfg, phase="dev")
    test = build_compositional_trials(tok, cfg, phase="test")

    for rel in ("R7_ioi", "R8_num_comp"):
        dev_pairs = {t.pair for t in dev[rel]}
        test_pairs = {t.pair for t in test[rel]}
        assert len(dev_pairs) == 12
        assert len(test_pairs) == 40
        # Zero overlap between dev and test pairs (or individual names!)
        dev_names = {n for p in dev_pairs for n in p.split("|")}
        test_names = {n for p in test_pairs for n in p.split("|")}
        assert dev_names.isdisjoint(test_names)
        # Every trial has exact token-length alignment and non-BOS concept positions
        for t in dev[rel] + test[rel]:
            assert len(t.src_ids) == len(t.don_ids)
            assert len(t.concept_positions) >= 1
            assert 0 not in t.concept_positions
            assert t.readout_position == len(t.src_ids) - 1
            assert set(t.answers.plus).isdisjoint(set(t.answers.minus))


def test_a55_stats_pipeline_and_summary():
    """Regression test: exercise family_test, toolkit_choices, correct_family, and _summary with configs/extensions/compositional.yaml."""
    from saeselect.stages import compositional as C
    from saeselect.stages import midpoint as M
    from saeselect.stages import selection as S2
    from saeselect.stages.equal_size import correct_family, family_test

    cfg = yaml.safe_load(open("configs/extensions/compositional.yaml", encoding="utf-8").read())
    cfg["analysis"]["bootstrap"]["n_resamples"] = 200
    sigs = ["NORM", "LL-OUT", "TL-OUT", "JL-OUT", "ATP", "MID", "IG", "ORACLE"]
    rows = []
    for rel in ("R7_ioi", "R8_num_comp"):
        for pid in range(6):
            for tpl in ("T1", "T2"):
                sets = {s: {"4": {"F": 0.2 + 0.05 * i + 0.01 * pid, "m": 1.0, "k": 4}} for i, s in enumerate(sigs)}
                metrics = {s: 0.1 + 0.05 * i for i, s in enumerate(sigs)}
                rows.append({
                    "trial": f"{rel}:p{pid}:{tpl}:fwd", "relation": rel, "pair": f"p{pid}", "template": tpl,
                    "direction": "fwd", "layer": 12, "site": "concept", "full_gain": 5.0,
                    "m": {"clean": -2.0, "donor": 3.0, "FULL": 3.0}, "sets": sets, "metrics": metrics,
                })
    pcfg_stat = {"m2_min_full_gain": 1.0, "analysis": cfg["analysis"]}
    pk = 4
    choices = {tier: S2.toolkit_choices(rows, pcfg_stat, cfg["toolkits"][tier], pk=pk) for tier in cfg["toolkits"]}
    sesoi = cfg["analysis"]["sesoi"]
    fam = {
        "JL-OUT - TL-OUT (M1)": family_test(
            rows, lambda r: r["metrics"]["JL-OUT"] - r["metrics"]["TL-OUT"],
            sesoi=sesoi["M1"], cfg=pcfg_stat, seed=1, sign=1,
        ),
        "MID - ATP (F at k = 4)": family_test(rows, M.f_diff("MID", "ATP", pk, 1.0), sesoi=sesoi["M2"], cfg=pcfg_stat, seed=2, sign=1),
        "toolkit one_gradient with JL-OUT - without (F at k = 4)": family_test(
            rows, M.toolkit_diff(choices["one_gradient"], pk, 1.0), sesoi=sesoi["M2"], cfg=pcfg_stat, seed=3, sign=1,
        ),
    }
    correct_family(
        fam,
        holm_alpha=float(cfg["analysis"]["holm_alpha"]),
        margin_alpha=float(cfg["analysis"]["margin_alpha"]),
        tost_alpha=float(cfg["analysis"]["tost_alpha"]),
    )
    for v in fam.values():
        v["adjusted_verdict"] = M.adjusted_verdict(v)
    report = {
        "model": "test", "phase": "dev", "primary_k": pk, "n_trials": len(rows), "seconds": 1.0,
        "eligible_by_rel": {"R7_ioi": [[12, "concept"]]},
        "analysis": S2._strip({"family": fam, "means": {"R7_ioi": {s: {"M1": 0.5, "F": 0.5} for s in sigs}}}),
    }
    summary = C._summary(report, sigs)
    assert "JL-OUT - TL-OUT (M1)" in summary
    assert "MID - ATP (F at k = 4)" in summary
