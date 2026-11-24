"""``python -m saeselect midpoint``: the midpoint gradient as a full selection signal.

    python -m saeselect midpoint --config configs/extensions/midpoint.yaml --model configs/models/<model>.yaml --phase dev --out runs/midpoint-dev-<m> --device cuda
    python -m saeselect midpoint --config configs/extensions/midpoint.yaml --phase test --frozen runs/midpoint-dev-<m>/frozen_protocol.json \
        --out runs/midpoint-test-<m> --device cuda

For one checkpoint, the integrated-gradients run's measurement with one step: MID scores each pool feature with the margin gradient at the midpoint of the
straight path from the source to the donor residual, on the support prompts, and its top-k sets are evaluated on the evaluation
prompt beside the parent's stored signals and the integrated-gradients run's stored IG sets. The development pass freezes the toolkit choices at two budgets
(one gradient, no gradient) and the cells where IG leads ATP by the margin. Both phases check agreement with the gradient-location run's stored MID.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from saeselect.provenance import EngineeringFailed, RunContractError, json_hash, seal_protocol, sha256_file, utc_now
from saeselect.results import write_results_zip
from saeselect.runner import Outcome, RunContext
from saeselect.stages import integrated_gradients as G
from saeselect.stages import selection as S2
from saeselect.stages.equal_size import _cell, correct_family, family_test

SIGNAL = "MID"


def _read(path: str) -> list[dict[str, Any]]:
    with zipfile.ZipFile(path) as z:
        return [json.loads(x) for x in io.TextIOWrapper(z.open("trials.jsonl"), encoding="utf-8")]


def _index(stored: list[dict[str, Any]], field: str) -> dict[tuple[str, str, str], Any]:
    """(parent, trial, cell) to the stored field. A duplicate key fails loudly: the join would be ambiguous."""
    out: dict[tuple[str, str, str], Any] = {}
    for s in stored:
        key = (s["parent"], s["trial"], _cell(s))
        if key in out:
            raise EngineeringFailed("input_archive", f"duplicate trial in a stored archive: {key}")
        out[key] = s[field]
    return out


def join_ig(rows: dict[str, list[dict[str, Any]]], stored: list[dict[str, Any]]) -> tuple[int, int]:
    """Adds the integrated-gradients run's IG sets to the rows of the same (parent, trial, cell). Returns (trials without one, trials)."""
    by_key = _index(stored, "ig")
    missing, total = 0, 0
    for parent, sub in rows.items():
        for r in sub:
            total += 1
            ig = by_key.get((parent, r["trial"], _cell(r)))
            if ig is None:
                missing += 1
                continue
            full = r.get("full_norm")
            r["sets"]["IG"] = {k: {"F": v["F"], "rho": v["norms"][1] / full if full and v.get("norms") else None} for k, v in ig["sets"].items()}
            r["metrics"]["IG"] = ig["M1"]
    return missing, total


def location_agreement(rows: dict[str, list[dict[str, Any]]], pks: dict[str, int], stored: list[dict[str, Any]],
                  seen: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Per parent with a seen cell: its trials there, how many have the gradient-location run's stored MID, and the mean |F| difference at the primary k."""
    refs = _index(stored, "profile")
    out: dict[str, dict[str, Any]] = {}
    for parent, cell in seen.items():
        if parent not in rows:
            continue
        at = [r for r in rows[parent] if _cell(r) == cell]
        diffs = []
        for r in at:
            ref = refs.get((parent, r["trial"], cell))
            f = S2._F_at(r, SIGNAL, pks[parent])
            if ref is not None and f is not None:
                diffs.append(abs(f - ref["MID"]))
        out[parent] = {"cell": cell, "trials": len(at), "matched": len(diffs), "mean_abs_F": float(np.mean(diffs)) if diffs else None}
    return out


def check_location(agreement: dict[str, dict[str, Any]], *, ceiling: float, max_unmatched_share: float) -> None:
    """The same computation as the gradient-location run's: nearly every trial must have a reference, and the mean difference must stay below the ceiling."""
    for parent, a in agreement.items():
        if not a["trials"] or (a["trials"] - a["matched"]) / a["trials"] > max_unmatched_share:
            raise EngineeringFailed("location_agreement", f"{parent} {a['cell']}: {a['matched']} of {a['trials']} trials have the gradient-location run's stored MID")
        gap = a["mean_abs_F"]
        if gap is None or not math.isfinite(gap) or gap > ceiling:
            raise EngineeringFailed("location_agreement", f"{parent} {a['cell']}: mean |F| difference from the gradient-location run's MID is {gap} (ceiling {ceiling})")


def f_diff(a: str, b: str, k: int, floor: float, cells: list[str] | None = None):
    def get(r):
        if r["full_gain"] < floor or (cells is not None and _cell(r) not in cells):
            return None
        x, y = S2._F_at(r, a, k), S2._F_at(r, b, k)
        return None if x is None or y is None else x - y
    return get


def toolkit_diff(choices: dict[str, Any], k: int, floor: float, cells: list[str] | None = None):
    """F of the frozen choice with JL-OUT minus without, per trial at its relation and cell."""
    def get(r):
        c = choices.get(r["relation"], {}).get(_cell(r))
        if r["full_gain"] < floor or not c or (cells is not None and _cell(r) not in cells):
            return None
        x, y = S2._F_at(r, c["with_jl"], k), S2._F_at(r, c["base"], k)
        return None if x is None or y is None else x - y
    return get


def informative_cells(rows, cfgs: dict[str, dict[str, Any]], pks: dict[str, int]) -> dict[str, bool]:
    """Per parent and cell: does IG lead ATP by more than the M2 SESOI on these (development) trials?"""
    out = {}
    for parent, sub in rows.items():
        pcfg = cfgs[parent]
        for cell in sorted({_cell(r) for r in sub}):
            x = S2._pair_mean([r for r in sub if _cell(r) == cell], f_diff("IG", "ATP", pks[parent], pcfg["m2_min_full_gain"]))
            out[f"{parent} | {cell}"] = bool(x is not None and x > pcfg["analysis"]["sesoi"]["M2"])
    return out


def cell_reading(informative: bool, ig_mid: dict[str, Any] | None, mid_atp: dict[str, Any] | None) -> str:
    """the midpoint run's declared reading of one cell."""
    if not informative:
        return "outside the informative set"
    if not ig_mid or not mid_atp:
        return "unresolved"
    if ig_mid["practically_better"]:
        return "MID falls short"
    if ig_mid["equivalent"] and mid_atp["better"]:
        return "MID matches IG"
    if ig_mid["worse"] and not ig_mid["equivalent"]:
        return "MID leads IG"
    return "unresolved"


def adjusted_verdict(v: dict[str, Any]) -> str:
    """The run-level reading, from the Holm-adjusted tests against zero, the margin and for equivalence. The plain label is unadjusted."""
    if v["practically_better_adjusted"]:
        return "practically better"
    if v["better_after_holm"] and v["equivalent_adjusted"]:
        return "above zero within the margin"
    if v["equivalent_adjusted"]:
        return "equivalent"
    if v["better_after_holm"]:
        return "better"
    if v["worse_adjusted"]:
        return "worse"
    return "inconclusive"


def analyze(rows: dict[str, list[dict[str, Any]]], cfgs: dict[str, dict[str, Any]], pks: dict[str, int], cfg: dict[str, Any], *,
            choices: dict[str, Any], informative: dict[str, bool], seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {"family": {}, "family_no_gradient": {}, "secondary": {}, "cells": {}, "edit_size": {}, "by_k": {}}
    names = [SIGNAL, "IG", *cfg["compare_selectors"]]
    seen = cfg.get("seen_cells") or {}
    for parent, sub in rows.items():
        pcfg, pk = cfgs[parent], pks[parent]
        floor, sesoi = pcfg["m2_min_full_gain"], pcfg["analysis"]["sesoi"]
        cells = sorted({_cell(r) for r in sub})
        new = [c for c in cells if c != seen.get(parent)]

        def test(value, *tag, margin=sesoi["M2"]):
            return family_test(sub, value, sesoi=margin, cfg=pcfg, seed=S2._hseed(seed, parent, *tag), sign=1)

        def m1_diff(a, b):
            def get(r):
                x, y = r["metrics"].get(a), r["metrics"].get(b)
                return None if x is None or y is None else x - y
            return get

        for a, b in cfg["family"]["contrasts"]:
            out["family"][f"{parent} | {a} - {b} (F at k = {pk}, new cells)"] = test(f_diff(a, b, pk, floor, new), "new", a, b)
            out["secondary"][f"{parent} | {a} - {b} (F at k = {pk}, all cells)"] = S2._strip(test(f_diff(a, b, pk, floor), "all", a, b))
        out["family"][f"{parent} | toolkit with JL-OUT - without, one gradient (F at k = {pk}, new cells)"] = test(
            toolkit_diff(choices[parent]["one_gradient"], pk, floor, new), "toolkit1")
        out["family_no_gradient"][f"{parent} | toolkit with JL-OUT - without, no gradient (F at k = {pk})"] = test(
            toolkit_diff(choices[parent]["no_gradient"], pk, floor), "toolkit0")
        for cell in cells:
            res = {}
            for a, b in cfg["secondary_F"]:
                res[f"{a} - {b}"] = S2._strip(test(f_diff(a, b, pk, floor, [cell]), "cell", cell, a, b))
                out["secondary"][f"{parent} | {cell} | {a} - {b} (F at k = {pk})"] = res[f"{a} - {b}"]
            key = f"{parent} | {cell}"
            out["cells"][key] = {"informative": bool(informative.get(key)), "seen_in_location_run": cell == seen.get(parent),
                                 "reading": cell_reading(bool(informative.get(key)), res.get("IG - MID"), res.get("MID - ATP"))}
        for a, b in cfg["secondary_M1"]:
            out["secondary"][f"{parent} | {a} - {b} (M1)"] = S2._strip(test(m1_diff(a, b), "M1", a, b, margin=sesoi["M1"]))
        for a, b in cfg["no_gradient_F"]:
            out["secondary"][f"{parent} | {a} - {b} (F at k = {pk}, all cells)"] = S2._strip(test(f_diff(a, b, pk, floor), "zero", a, b))
        out["edit_size"][parent] = {n: S2._pair_mean(sub, lambda r, n=n: ((r["sets"].get(n) or {}).get(str(pk)) or {}).get("rho")
                                                     if r["full_gain"] >= floor else None) for n in names}
        per_k = {}
        for k in sorted({int(k) for r in sub for k in r["sets"][SIGNAL]}):
            per_k[str(k)] = {n: S2._pair_mean(sub, lambda r, n=n, k=k: S2._F_at(r, n, k) if r["full_gain"] >= floor else None) for n in names}
        out["by_k"][parent] = per_k
    kw = {"holm_alpha": float(cfg["holm_alpha"]), "margin_alpha": float(cfg["margin_alpha"]), "tost_alpha": float(cfg["tost_alpha"])}
    for fam in (out["family"], out["family_no_gradient"]):
        correct_family(fam, **kw)
        for v in fam.values():
            if v:
                v["adjusted_verdict"] = adjusted_verdict(v)
    return S2._strip(out)


def run(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    if ctx.phase not in ("dev", "test"):
        raise RunContractError("midpoint needs --phase dev or --phase test")
    if ctx.phase == "test" and json_hash(cfg) != json_hash(ctx.frozen["config"]):
        raise RunContractError("--config differs from the frozen protocol; a change needs an amendment")
    if cfg.get("signal") != SIGNAL or int(cfg["ig_steps"]) != 1:
        raise RunContractError("This run is the midpoint gradient: signal MID with ig_steps 1")
    name, parents = G._parents(ctx)
    hashes = {p["key"]: p["frozen_protocol"]["protocol_hash"] for p in parents}
    if ctx.phase == "test" and ctx.frozen.get("parents") != hashes:
        raise RunContractError("the parents' protocols differ from the midpoint run's frozen protocol")
    ig_path = cfg["ig_results"][name][ctx.phase]
    loc_path = cfg["location_results"][ctx.phase]
    inputs = {str(x): sha256_file(x) for x in (ig_path, loc_path)}  # read before the model loads: a missing file fails early
    ig_cfg, loc_cfg = _read(ig_path), _read(loc_path)

    m = G.measure(ctx, cfg, parents, signal=SIGNAL)
    rows, cfgs, pks = m["rows"], m["cfgs"], m["pks"]
    missing, total = join_ig(rows, ig_cfg)
    if total and missing / total > float(cfg["max_parity_exclusion_share"]):
        raise EngineeringFailed("ig_join", f"{missing} of {total} trials have no stored IG set in {ig_path}")
    agreement = location_agreement(rows, pks, loc_cfg, cfg.get("seen_cells") or {})
    check_location(agreement, ceiling=float(cfg["location_agreement_max"]), max_unmatched_share=float(cfg["max_parity_exclusion_share"]))
    write_results_zip(ctx.run.path, {"trials.jsonl": "".join(json.dumps(x, sort_keys=True, default=S2._jsonable) + "\n" for x in m["raw"])})

    if ctx.phase == "dev":
        choices = {key: {tier: S2.toolkit_choices(sub, cfgs[key], cfg["toolkits"][tier], pk=pks[key]) for tier in cfg["toolkits"]}
                   for key, sub in rows.items()}
        info = ctx.derive("midpoint.informative_cells", informative_cells(rows, cfgs, pks),
                          procedure="per parent and cell, whether IG - ATP on F at the primary k exceeds the M2 SESOI on development trials",
                          inputs={"run": ctx.run.path.as_posix()}, numbers={})
    else:
        choices, info = ctx.frozen["toolkit_choices"], ctx.frozen["informative_cells"]
    analysis = analyze(rows, cfgs, pks, cfg, choices=choices, informative=info, seed=int(cfg["seed"]))
    report = json.loads(json.dumps({
        "phase": ctx.phase, "model": name, "parents": m["provenance"], "inputs": inputs, "n_trials": len(m["raw"]),
        "atp_parity_max": m["atp_parity_max"], "atp_parity_tolerance": m["atp_tol"], "parity_excluded": m["excluded"],
        "ig_missing": missing, "location_agreement": agreement, "toolkit_choices": choices, "informative_cells": info,
        "timing": {"seconds": m["seconds"], "backward_passes": m["backward"], "seconds_per_trial": m["seconds"] / len(m["raw"]) if m["raw"] else None},
        "analysis": analysis}, default=S2._jsonable))
    summary = _summary(report)
    if ctx.phase == "dev":
        protocol = {"stage": "midpoint", "smoke": ctx.smoke, "code_commit": ctx.git.get("commit"),
                    "source_run": ctx.run.path.as_posix(), "created_at": utc_now(), "config": cfg, "model": parents[0]["frozen_protocol"]["model"],
                    "parents": hashes, "toolkit_choices": choices, "informative_cells": info}
        frozen_protocol = seal_protocol(protocol)
        ctx.run.write_json("frozen_protocol.json", frozen_protocol)
        report["frozen_protocol_hash"] = frozen_protocol["protocol_hash"]
        return Outcome(status="FROZEN_AWAITING_APPROVAL", summary=summary, report=report, send_back=["frozen_protocol.json", "results.zip"])
    return Outcome(status="PASS", summary=summary, report=report, send_back=["results.zip"])


def _ci(c: dict[str, Any] | None) -> str:
    if not c:
        return "n/a"
    s = f"{c['estimate']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] {c['label']}"
    return s + (f", Holm p {c['p_holm']:.3g}" if c.get("p_holm") is not None else "")


def _summary(report: dict[str, Any]) -> str:
    a, tm = report["analysis"], report["timing"]
    spt = tm["seconds_per_trial"]
    lines = ["# The midpoint gradient as a full selection signal", "",
             f"`{report['model']}`, phase {report['phase']}: {report['n_trials']} trial-cells over " + ", ".join(report["parents"]) + ". "
             f"ATP parity: worst M1 difference {report['atp_parity_max']:.2g} (tolerance {report['atp_parity_tolerance']:.2g}); "
             f"{len(report['parity_excluded'])} trials excluded beyond it; {report['ig_missing']} without a stored IG set. "
             f"Agreement with the gradient-location run's MID per parent: {report['location_agreement']}. "
             f"Whole-run timing: {tm['seconds']:.0f} s, {tm['backward_passes']} backward passes" + (f", {spt:.2f} s per trial-cell." if spt else "."),
             ""]
    for title, fam in (("Family (Holm across the checkpoint's eight; the decomposition analysis's margin tests beside it)", a["family"]),
                       ("No-gradient family (Holm across its two)", a["family_no_gradient"])):
        lines += [f"## {title}", "", "| Contrast | Adjusted verdict | Estimate [95%], unadjusted label, Holm | Margin / TOST / reversed, Holm p |",
                  "|---|---|---|---|"]
        for k, v in fam.items():
            mt = "n/a" if not v else f"{v['p_margin_holm']:.3g} / {v['p_tost_holm']:.3g} / {v['p_reversed_holm']:.3g}"
            lines.append(f"| {k} | {v['adjusted_verdict'] if v else 'n/a'} | {_ci(v)} | {mt} |")
        lines.append("")
    lines += ["## Reading per cell (declared)", ""]
    for k, v in a["cells"].items():
        lines.append(f"- {k}: {v['reading']}" + (" (the gradient-location run measured this cell)" if v["seen_in_location_run"] else "")
                     + ("" if v["informative"] else "; IG does not lead ATP by the margin on development trials"))
    lines += ["", "## Secondary (unadjusted)", ""] + [f"- {k}: {_ci(v)}" for k, v in a["secondary"].items()]
    lines += ["", "## Mean edit size at the primary k (descriptive)", ""]
    for parent, per in a["edit_size"].items():
        lines.append(f"- {parent}: " + ", ".join(f"{n} {v:.3f}" for n, v in per.items() if v is not None))
    lines += ["", "## Recovered share per k (pair means, descriptive)", ""]
    for parent, per in a["by_k"].items():
        lines.append(f"- {parent}: " + "; ".join(f"k = {k}: " + ", ".join(f"{n} {v:.3f}" for n, v in vals.items() if v is not None)
                                                  for k, vals in per.items()))
    lines += ["", "## Next step", "", "Send back the files in the status line."]
    return "\n".join(lines) + "\n"
