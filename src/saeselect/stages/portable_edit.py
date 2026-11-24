"""``python -m saeselect portable-edit``: a portable additive edit.

    python -m saeselect portable-edit --config configs/extensions/portable_edit.yaml --model configs/models/<model>.yaml --phase dev --out runs/portable-edit-dev-<m> --device cuda
    python -m saeselect portable-edit --config configs/extensions/portable_edit.yaml --phase test --frozen runs/portable-edit-dev-<m>/frozen_protocol.json \
        --out runs/portable-edit-test-<m> --device cuda

For one checkpoint, on every stored trial at or above the M2 floor at every eligible cell of its Stage 2 runs: a signal's features and their
coefficients both come from the support prompts (the trial's other templates, same pair and direction). The coefficient of a feature is its
signed activation change averaged over the support prompts, position by position within the site. The edit adds that displacement to the
evaluation source's residual (an additive steering intervention, error term kept). The evaluation prompt's donor does not enter the edit;
its stored margins are read only as references. Forward passes only.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from saeselect import artifacts as A
from saeselect import signals as S
from saeselect.hooks import EditSpec
from saeselect.models import load_model
from saeselect.patching import PatchEvaluator, as_ids, clean_run
from saeselect.provenance import EngineeringFailed, RunContractError, json_hash, seal_protocol, sha256_file, utc_now
from saeselect.readout import answer_margin, is_tie, margin_bf16_head
from saeselect.results import write_results_zip
from saeselect.runner import Outcome, RunContext
from saeselect.stages import integrated_gradients as G
from saeselect.stages import midpoint as M
from saeselect.stages import selection as S2
from saeselect.stages.inventory import _sample
from saeselect.stages.equal_size import _cell, correct_family, family_test
from saeselect.stages.joint_selection import Prompt
from saeselect.tasks.tokenization import encode_prompt

SIGNAL = "MID"
ENDPOINTS = ("G", "F", "donor", "source", "tie", "switch")


def _finite(label: str, *values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise EngineeringFailed("nonfinite", f"{label}: a non-finite value in {values}")


class Target:
    """The evaluation prompt's source: where the edit goes and how its margin is read. It never touches the donor record."""

    def __init__(self, handle, cache, t: S2.Trial, site: str, *, causal: str, strategy: str, batch_size: int):
        src = cache.get(t.source)
        self.ids, self.positions = src["ids"], src["sites"][site]
        ids, readout = as_ids(self.ids, handle.device), t.source.meta["readout_position"]
        self.ev = PatchEvaluator(handle, ids, t.answers, readout=readout, mode=causal, strategy=strategy, batch_size=batch_size)
        self.serial = None if strategy == "serial" else PatchEvaluator(handle, ids, t.answers, readout=readout, mode=causal, strategy="serial")


def check_alignment(target: Target, supports: list[Prompt], site: str, label: str, template: str) -> None:
    """A support prompt is another template. At a concept cell, position j of the site is the same token in every template; at a readout
    cell it is the last prompt token."""
    tokens = [target.ids[i] for i in target.positions]
    for p in supports:
        if p.t.template == template:
            raise EngineeringFailed("alignment", f"{label}: support prompt {p.t.key} is the evaluation template")
        if len(p.positions) != len(tokens) or (site == "concept" and [p.ids[i] for i in p.positions] != tokens):
            raise EngineeringFailed("alignment", f"{label}: support prompt {p.t.key} does not align with the evaluation prompt at the {site} site")


def derive_tau(ctx: RunContext, handle, family: str, records, spec: dict[str, Any]) -> float:
    """A task without a Stage 0 tolerance gets one on its development prompts by Stage 0's N6 procedure."""
    diffs = []
    for r in _sample(list(records), int(spec["n_prompts_per_family"]), key=f"N6:{family}", seed=int(spec["seed"])):
        _, h_final = clean_run(handle, as_ids(encode_prompt(handle.tokenizer, r.prompt, r.prompt_format), handle.device), [], mode="bf16")
        row, ans = h_final[r.meta["readout_position"]], S2._answers(r)
        diffs.append(abs(float(answer_margin(row, handle.head, ans)) - float(margin_bf16_head(row, handle.head, ans))))
    return ctx.derive(f"portable.tau_tie.{family}", float(np.quantile(diffs, spec["quantile"])),
                      procedure=f"{spec['quantile']} quantile of |m_FP32 - m_BF16 head| at the readout of dev prompts (Stage 0's N6, for a task it did not cover)",
                      inputs={"family": family, "n_prompts": len(diffs)}, numbers={"median": float(np.median(diffs)), "max": float(max(diffs))})


def support_coefficients(supports: list[Prompt], feats: list[int]) -> torch.Tensor:
    """[|P|, len(feats)]: each feature's signed activation change, averaged over all support prompts. A feature outside a prompt's pool
    changed by exactly 0 at every position there."""
    first = supports[0].da
    out = torch.zeros(first.shape[0], len(feats), dtype=first.dtype, device=first.device)
    for p in supports:
        have = [(j, p.col[f]) for j, f in enumerate(feats) if f in p.col]
        if have:
            js = torch.as_tensor([j for j, _ in have], device=first.device)
            cols = torch.as_tensor([c for _, c in have], device=first.device)
            out[:, js] += p.da.index_select(1, cols)
    return out / len(supports)


def set_deltas(coef: torch.Tensor, feats: list[int], W_dec: torch.Tensor, sets: list[tuple[int, ...]]) -> list[torch.Tensor]:
    """The [|P|, d] edit of each feature set: its coefficients times its decoder rows."""
    if not sets:
        return []
    col = {f: j for j, f in enumerate(feats)}
    W = W_dec.index_select(0, torch.as_tensor(feats, device=W_dec.device))
    out = []
    for s in sets:
        j = torch.as_tensor([col[f] for f in s], device=coef.device)
        out.append(coef.index_select(1, j) @ W.index_select(0, j))
    return out


def reference_deltas(supports: list[Prompt]) -> dict[str, torch.Tensor]:
    """The support-mean change of all features together (PORT-SAE-ALL) and of the whole residual (PORT-RES)."""
    return {"PORT-SAE-ALL": torch.stack([p.da.float() @ p.W.float() for p in supports]).mean(0),
            "PORT-RES": torch.stack([p.full for p in supports]).mean(0)}


def portable_margins(target: Target, supports: list[Prompt], selections: dict[str, dict[str, list[int]]], W_dec: torch.Tensor, layer: int,
                     m_clean: float, *, check: torch.Tensor | None = None, n_serial: int = 0) -> dict[str, Any]:
    """Margin and norms of every selection and reference, built from the support prompts alone, each distinct set once. ``check`` is one more
    edit in the same batch, read only by the parity gate. The first ``n_serial`` portable edits are evaluated again serially (rule 8)."""
    wanted = sorted({tuple(sorted(s)) for per in selections.values() for s in per.values() if s})
    feats = sorted({f for s in wanted for f in s})
    refs = reference_deltas(supports)
    edits = [*set_deltas(support_coefficients(supports, feats), feats, W_dec, wanted), *refs.values()]
    batch = [*edits, *([] if check is None else [check])]
    if not all(bool(torch.isfinite(d).all()) for d in batch):
        raise EngineeringFailed("nonfinite", "a non-finite coefficient or edit")
    specs = [[EditSpec(layer=layer, positions=target.positions, delta=d)] for d in batch]
    res = target.ev.evaluate(specs)
    for x in res:
        _finite("an edit's margin or norms", x.margin, x.intended_norm, x.realized_norm)
    n_probe = min(n_serial, len(edits)) if target.serial is not None else 0
    serial_diff = None
    if n_probe:
        serial_diff = max(abs(a.margin - b.margin) for a, b in zip(target.serial.evaluate(specs[:n_probe]), res))
        _finite("the batched-against-serial difference", serial_diff)

    def entry(x) -> dict[str, Any]:
        return {"margin": x.margin, "norms": [x.intended_norm, x.realized_norm]}

    by_set = dict(zip(wanted, res))
    blank = {"margin": m_clean, "norms": [0.0, 0.0]}
    return {"sets": {n: {k: entry(by_set[tuple(sorted(s))]) if s else blank for k, s in per.items()} for n, per in selections.items()},
            "references": {n: entry(x) for n, x in zip(refs, res[len(wanted):])}, "n_forward": len(batch) + n_probe, "serial_diff": serial_diff,
            "check_margin": res[-1].margin if check is not None else None}


def endpoints(e: dict[str, Any], *, m_clean: float, m_full: float, tau: float, full_norm: float | None) -> dict[str, float | None]:
    """Margin gain G, recovered share F, the answer outcome (donor, source or tie) on a fixed denominator, the source-to-donor switch (a tie is
    never a switch) and the edit size."""
    m = e["margin"]
    tie = is_tie(m, tau)
    donor = m > 0 and not tie
    return {"G": m - m_clean, "F": S.recovery(m, m_clean, m_full), "donor": float(donor), "source": float(m < 0 and not tie), "tie": float(tie),
            "switch": float(donor and m_clean < 0 and not is_tie(m_clean, tau)),
            "rho": e["norms"][1] / full_norm if full_norm and e.get("norms") else None}


def measure(ctx: RunContext, cfg: dict[str, Any], parents: list[dict[str, Any]], stored: list[dict[str, Any]],
            frozen_tau: dict[str, dict[str, float]] | None) -> dict[str, Any]:
    handle = load_model(parents[0]["frozen_protocol"]["model"], device=ctx.device)
    names = list(cfg["compare_selectors"])
    mid_of = M._index(stored, SIGNAL.lower())
    max_missing = float(cfg["max_missing_share"])
    rows: dict[str, list[dict[str, Any]]] = {}
    raw: list[dict[str, Any]] = []
    cfgs, pks, provenance, n_support, taus = {}, {}, {}, {}, {}
    native_max, serial_max, seconds, forwards, attempted, missing, unprobed = 0.0, 0.0, 0.0, 0, 0, 0, 0
    for p in parents:
        pf, key, data, prov = p["frozen_protocol"], p["key"], p["data"], p["prov"]
        model_cfg = pf["model"]
        provenance[key] = {"run": p["run_dir"].as_posix(), "parent_protocol_hash": pf["protocol_hash"], **prov}
        pcfg = pf.get("config_resolved") or S2._resolve(pf["config"])
        cfgs[key], pks[key] = pcfg, int(pf["primary_k"])
        pk = pks[key]
        s0 = ctx.load_upstream(Path(pf["stage0_run"]) / "stage0_decisions.json")
        causal = s0.get("causal_mode", s0["precision_mode"])
        strategy = {(True, True): "batched_suffix", (True, False): "batched", (False, True): "suffix", (False, False): "serial"}[
            (bool(s0["batching_allowed"]), bool(s0["suffix_caching_allowed"]))]
        batch_size = int(s0.get("batch_size", 8))
        tol, n_serial = float(pcfg["parity_probe"]["max_abs_margin_diff"]), int(pcfg["parity_probe"]["n_sets"])
        _finite(f"parity tolerance of {key}", tol)
        ks = [str(k) for k in sorted(int(k) for k in pcfg["k_grid"])]
        floor = pcfg["m2_min_full_gain"]
        trials: dict[str, S2.Trial] = {}
        tau_of: dict[str, float] = {}
        for family in pf["relations"]:
            _, records = S2._load(Path(pcfg["data_dir"]), family, ctx.phase)
            for t in S2.build_trials(records, family):
                trials[t.key] = t
            if frozen_tau is None:
                tau_of[family] = float(s0["tau_tie"][family]) if family in s0["tau_tie"] else derive_tau(ctx, handle, family, records, cfg["tau_tie_new_tasks"])
        if frozen_tau is not None:
            tau_of = {f: float(v) for f, v in frozen_tau[key].items()}
            if set(tau_of) != set(pf["relations"]):
                raise RunContractError(f"{key}: the frozen tie tolerances cover {sorted(tau_of)}, the parent's relations are {sorted(pf['relations'])}")
        _finite(f"tie tolerances of {key}", *tau_of.values())
        taus[key] = tau_of
        cells = list(pf["eligible_cells"])
        cache = S2.PromptCache(handle, sorted({int(c.split("/")[0]) for c in cells}), causal)
        out: list[dict[str, Any]] = []
        for cell in cells:
            layer, site = int(cell.split("/")[0]), cell.split("/")[1]
            u = s0["sae"][str(layer)]
            sae = A.load_sae_for(model_cfg, layer=layer, width=u["width"], l0=u["l0"], d_model=handle.d_model, suffix=u.get("suffix", ""),
                                 device=ctx.device, convention=u.get("convention"), repo_id=u.get("repo_id"), revision=u.get("revision"))
            at_cell = {(r["pair"], r["direction"], r["template"]): r for r in data["rows"] if _cell(r) == cell}
            todo = [r for r in at_cell.values() if r["full_gain"] >= floor]
            if ctx.limit is not None:
                keep = sorted({r["pair"] for r in todo})[: ctx.limit]
                todo = [r for r in todo if r["pair"] in keep]

            def prompt(t):
                return Prompt(handle, sae, cache, t, layer, site, causal=causal, strategy=strategy, batch_size=batch_size)

            for r in sorted(todo, key=lambda x: x["trial"]):
                attempted += 1
                mid = mid_of.get((key, r["trial"], cell))
                if mid is None:  # the trial the midpoint run excluded; counted against the declared share below
                    missing += 1
                    continue
                t0 = time.perf_counter()
                label = f"{r['trial']} at {cell}"
                tau = tau_of[r["relation"]]
                sup_keys = [(r["pair"], r["direction"], tpl) for tpl in r["support_templates"]]
                absent = [k for k in sup_keys if k not in at_cell]
                if absent or not sup_keys:
                    raise EngineeringFailed("support", f"{label}: support prompts {absent or 'none'} are not in the parent's rows")
                t = trials[r["trial"]]
                target = Target(handle, cache, t, site, causal=causal, strategy=strategy, batch_size=batch_size)
                supports = [prompt(trials[at_cell[k]["trial"]]) for k in sup_keys]
                check_alignment(target, supports, site, label, r["template"])
                selections = {n: {k: r["sets"][n][k]["selected"] for k in ks} for n in names}
                selections[SIGNAL] = {k: mid["sets"][k]["selected"] for k in ks}
                m_clean, m_full = r["m"]["clean"], r["m"]["FULL"]
                _finite(f"{label}: stored margins", m_clean, m_full)

                # The parity check's edit is built from the evaluation prompt's own changes and is read only by the gate below.
                probe = r["sets"]["JL-OUT"][ks[-1]]
                check = None
                if probe["selected"]:
                    feats = sorted(probe["selected"])
                    check = set_deltas(support_coefficients([prompt(t)], feats), feats, sae.W_dec, [tuple(feats)])[0]
                got = portable_margins(target, supports, selections, sae.W_dec, layer, m_clean, check=check, n_serial=n_serial)
                portable, refs = got["sets"], got["references"]
                forwards += got["n_forward"]
                diff = 0.0
                if check is None:
                    unprobed += 1
                else:
                    diff = abs(got["check_margin"] - probe["margin"])
                    _finite(f"{label}: parity", diff)
                    if diff > tol:
                        raise EngineeringFailed("parity", f"{label}: the stored JL-OUT set re-evaluated in the batch gives {got['check_margin']:.6g}, "
                                                          f"stored {probe['margin']:.6g} (tolerance {tol})")
                native_max = max(native_max, diff)
                if got["serial_diff"] is not None:
                    if got["serial_diff"] > tol:
                        raise EngineeringFailed("parity", f"{label}: batched and serial margins differ by {got['serial_diff']:.3g} (tolerance {tol})")
                    serial_max = max(serial_max, got["serial_diff"])

                full_norm = (r.get("ref_norms") or {}).get("FULL", [None, None])[1]
                native = {n: {"margin": r["sets"][n][str(pk)]["margin"], "norms": r["sets"][n][str(pk)]["norms"]} for n in names}
                native[SIGNAL] = {"margin": mid["sets"][str(pk)]["margin"], "norms": mid["sets"][str(pk)]["norms"]}
                _finite(f"{label}: stored native margins", *(e["margin"] for e in native.values()))

                def ep(e):
                    return endpoints(e, m_clean=m_clean, m_full=m_full, tau=tau, full_norm=full_norm)

                n_support[len(supports)] = n_support.get(len(supports), 0) + 1
                dt = time.perf_counter() - t0
                seconds += dt
                raw.append({"parent": key, "trial": r["trial"], "relation": r["relation"], "pair": r["pair"], "template": r["template"],
                            "direction": r["direction"], "layer": layer, "site": site, "full_gain": r["full_gain"], "n_support": len(supports),
                            "m_clean": m_clean, "m_full": m_full, "tau": tau, "full_norm": full_norm, "portable": portable, "references": refs,
                            "native": native, "parity": diff, "serial_parity": got["serial_diff"], "seconds": dt})
                out.append({"trial": r["trial"], "relation": r["relation"], "pair": r["pair"], "layer": layer, "site": site, "full_gain": r["full_gain"],
                            "sets": {n: {k: ep(e) for k, e in per.items()} for n, per in portable.items()},
                            "native": {n: {str(pk): ep(e)} for n, e in native.items()},
                            "refs": {**{n: ep(e) for n, e in refs.items()},
                                     "clean": ep({"margin": m_clean, "norms": [0.0, 0.0]}),
                                     "FULL": ep({"margin": m_full, "norms": r["ref_norms"]["FULL"]})}})
            del sae
            S2._free()
        if not out:
            raise EngineeringFailed("cohort", f"{key}: no trial in the cohort")
        rows[key] = out
    del handle
    S2._free()
    if missing / attempted > max_missing:
        raise EngineeringFailed("midpoint_join", f"{missing} of {attempted} trials have no stored MID set")
    if unprobed / attempted > max_missing:
        raise EngineeringFailed("parity", f"{unprobed} of {attempted} trials have no stored set for the parity check")
    return {"rows": rows, "raw": raw, "cfgs": cfgs, "pks": pks, "provenance": provenance, "native_parity_max": native_max, "serial_parity_max": serial_max,
            "unprobed": unprobed, "missing": missing, "attempted": attempted, "seconds": seconds, "forwards": forwards,
            "n_support": {str(k): v for k, v in sorted(n_support.items())}, "taus": taus}


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def on_endpoint(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """The rows as the new-task runs's toolkit rule reads them, with this endpoint in the place of F."""
    return [{**r, "sets": {n: {k: {"F": e[key]} for k, e in per.items()} for n, per in r["sets"].items()}} for r in rows]


def gain_margins(rows: dict[str, list[dict[str, Any]]], share: float) -> dict[str, float]:
    """Per parent: the declared share of the median full-patch gain of the cohort's trial-cells, in log-odds. Derived on development trials only."""
    return {p: float(share * statistics.median(r["full_gain"] for r in sub)) for p, sub in rows.items() if sub}


def _val(r: dict[str, Any], name: str, k: int, key: str, where: str = "sets") -> float | None:
    return ((r[where].get(name) or {}).get(str(k)) or {}).get(key)


def diff_of(a: str, b: str, k: int, key: str, *, where: str = "sets", cell: str | None = None, site: str | None = None):
    def get(r):
        if (cell and _cell(r) != cell) or (site and r["site"] != site):
            return None
        x, y = _val(r, a, k, key, where), _val(r, b, k, key, where)
        return None if x is None or y is None else x - y
    return get


def toolkit_of(choices: dict[str, Any], k: int, key: str, where: str = "sets"):
    """The endpoint of the frozen choice with JL-OUT minus without, per trial at its relation and cell."""
    def get(r):
        c = choices.get(r["relation"], {}).get(_cell(r))
        if not c:
            return None
        x, y = _val(r, c["with_jl"], k, key, where), _val(r, c["base"], k, key, where)
        return None if x is None or y is None else x - y
    return get


def members(contrasts: list[tuple[str, str]], choices: dict[str, Any], k: int) -> list[tuple[str, Any]]:
    """The five contrasts of a run, each as (label, value function of (endpoint, native or portable))."""
    out: list[tuple[str, Any]] = [(f"{a} - {b}", lambda key, where, a=a, b=b: diff_of(a, b, k, key, where=where)) for a, b in contrasts]
    out.append((f"{SIGNAL} - clean", lambda key, where: lambda r: _val(r, SIGNAL, k, key, where)))
    for tier, tag in (("one_gradient", "one gradient"), ("no_gradient", "no gradient")):
        out.append((f"toolkit with JL-OUT - without, {tag}", lambda key, where, tier=tier: toolkit_of(choices[tier], k, key, where)))
    return out


def extension_reading(contrast: dict[str, Any] | None, efficacy: dict[str, Any] | None) -> str:
    """The declared reading of MID against another signal, from Holm-adjusted tests (the precedence of the adjusted verdict)."""
    if not contrast or not efficacy:
        return "unresolved"
    if contrast["practically_better_adjusted"]:
        return "extends" if efficacy["practically_better_adjusted"] else "leads, without an established practically meaningful gain over clean"
    if contrast["equivalent_adjusted"]:
        return "no advantage beyond the margin"
    if contrast["worse_adjusted"]:
        return "reversed"
    return "unresolved"


def analyze(rows: dict[str, list[dict[str, Any]]], cfgs: dict[str, dict[str, Any]], pks: dict[str, int], cfg: dict[str, Any], *,
            choices: dict[str, Any], margins: dict[str, float], seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {"family": {}, "readings": {}, "secondary": {}, "policies": {}, "by_k": {}, "toolkit_identity": {}}
    names = [SIGNAL, *cfg["compare_selectors"]]
    contrasts = [(a, b) for a, b in cfg["family"]["contrasts"]]
    for parent, sub in rows.items():
        pcfg, pk, d = cfgs[parent], pks[parent], margins[parent]
        f_margin = pcfg["analysis"]["sesoi"]["M2"]

        def test(value, *tag, margin=d):
            return family_test(sub, value, sesoi=margin, cfg=pcfg, seed=S2._hseed(seed, parent, *tag), sign=1)

        for label, get in members(contrasts, choices[parent], pk):
            out["family"][f"{parent} | {label} (G at k = {pk})"] = test(get("G", "sets"), "G", label)
            out["secondary"][f"{parent} | {label} (F at k = {pk})"] = S2._strip(test(get("F", "sets"), "F", label, margin=f_margin))
            out["secondary"][f"{parent} | native edits | {label} (G at k = {pk})"] = S2._strip(test(get("G", "native"), "native", label))
        for a, b in contrasts:
            out["secondary"][f"{parent} | {a} - {b} (switch share at k = {pk})"] = S2._mean_ci(
                sub, diff_of(a, b, pk, "switch"), pcfg, S2._hseed(seed, parent, "switch", a, b))
            for site in sorted({r["site"] for r in sub}):
                out["secondary"][f"{parent} | {site} site | {a} - {b} (G at k = {pk})"] = S2._strip(test(diff_of(a, b, pk, "G", site=site), "site", site, a, b))
            for cell in sorted({_cell(r) for r in sub}):
                out["secondary"][f"{parent} | {cell} | {a} - {b} (G at k = {pk})"] = S2._strip(test(diff_of(a, b, pk, "G", cell=cell), "cell", cell, a, b))
        for tier, tag in (("one_gradient", "one gradient"), ("no_gradient", "no gradient")):
            picks = [v for cs in choices[parent][tier].values() for v in cs.values()]
            out["toolkit_identity"][f"{parent} | {tag}"] = {"chosen_jl": sum(v["with_jl"] == "JL-OUT" for v in picks), "relation_cells": len(picks)}

        table: dict[str, Any] = {}
        for scope in ["all", *sorted({r["site"] for r in sub})]:
            at = sub if scope == "all" else [r for r in sub if r["site"] == scope]

            def stat(get, *tag):
                return S2._mean_ci(at, get, pcfg, S2._hseed(seed, parent, "policy", scope, *tag))

            entry: dict[str, Any] = {}
            for n in names:
                entry[n] = {"portable": {key: stat(lambda r, key=key, n=n: _val(r, n, pk, key), n, key) for key in ENDPOINTS},
                            "native": {key: stat(lambda r, key=key, n=n: _val(r, n, pk, key, "native"), n, "native", key) for key in ENDPOINTS},
                            "rho": S2._pair_mean(at, lambda r, n=n: _val(r, n, pk, "rho"))}
            for n in ("clean", "PORT-SAE-ALL", "PORT-RES", "FULL"):
                entry[n] = {"reference": {key: stat(lambda r, key=key, n=n: r["refs"][n][key], n, "ref", key) for key in ENDPOINTS},
                            "rho": S2._pair_mean(at, lambda r, n=n: r["refs"][n]["rho"])}
            table[scope] = entry
        out["policies"][parent] = table
        per_k = {}
        for k in sorted({int(k) for r in sub for k in r["sets"][SIGNAL]}):
            per_k[str(k)] = {n: {key: S2._pair_mean(sub, lambda r, n=n, k=k, key=key: _val(r, n, k, key)) for key in ("G", "F", "switch")} for n in names}
        out["by_k"][parent] = per_k
    kw = {"holm_alpha": float(cfg["holm_alpha"]), "margin_alpha": float(cfg["margin_alpha"]), "tost_alpha": float(cfg["tost_alpha"])}
    correct_family(out["family"], **kw)
    for v in out["family"].values():
        if v:
            v["adjusted_verdict"] = M.adjusted_verdict(v)
    for parent in rows:
        pk = pks[parent]
        efficacy = out["family"].get(f"{parent} | {SIGNAL} - clean (G at k = {pk})")
        each = [extension_reading(out["family"].get(f"{parent} | {a} - {b} (G at k = {pk})"), efficacy) for a, b in contrasts]
        out["readings"].update({f"{parent} | {a} - {b}": x for (a, b), x in zip(contrasts, each)})
        out["readings"][f"{parent} | MID over every compared signal"] = "extends" if all(x == "extends" for x in each) else "not established"
    return S2._strip(out)


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------


def run(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    if ctx.phase not in ("dev", "test"):
        raise RunContractError("portable needs --phase dev or --phase test")
    if ctx.phase == "test" and json_hash(cfg) != json_hash(ctx.frozen["config"]):
        raise RunContractError("--config differs from the frozen protocol; a change needs an amendment")
    if cfg.get("signal") != SIGNAL:
        raise RunContractError("The portable edit reads the midpoint gradient's stored selections: signal MID")
    name, parents = G._parents(ctx)
    hashes = {p["key"]: p["frozen_protocol"]["protocol_hash"] for p in parents}
    if ctx.phase == "test" and ctx.frozen.get("parents") != hashes:
        raise RunContractError("the parents' protocols differ from the portable edit's frozen protocol")
    mid_path = cfg["midpoint_results"][name][ctx.phase]
    inputs = {str(mid_path): sha256_file(mid_path)}  # read before the model loads: a missing file fails early
    stored = M._read(mid_path)

    m = measure(ctx, cfg, parents, stored, None if ctx.phase == "dev" else ctx.frozen["tau_tie"])
    rows, cfgs, pks = m["rows"], m["cfgs"], m["pks"]
    write_results_zip(ctx.run.path, {"trials.jsonl": "".join(json.dumps(x, sort_keys=True, default=S2._jsonable) + "\n" for x in m["raw"])})

    if ctx.phase == "dev":
        choices = {key: {tier: S2.toolkit_choices(on_endpoint(sub, "G"), cfgs[key], cfg["toolkits"][tier], pk=pks[key]) for tier in cfg["toolkits"]}
                   for key, sub in rows.items()}
        share = float(cfg["margin_share"])
        margins = ctx.derive("portable.margin_gain_sesoi", gain_margins(rows, share),
                             procedure=f"per parent, {share} of the median full-patch gain over the cohort's development trial-cells (log-odds)",
                             inputs={"run": ctx.run.path.as_posix()},
                             numbers={p: {"median_full_gain": statistics.median(r["full_gain"] for r in sub), "n_trial_cells": len(sub)}
                                      for p, sub in rows.items()})
    else:
        choices, margins = ctx.frozen["toolkit_choices"], ctx.frozen["margin_gain_sesoi"]
    analysis = analyze(rows, cfgs, pks, cfg, choices=choices, margins=margins, seed=int(cfg["seed"]))
    report = json.loads(json.dumps({
        "phase": ctx.phase, "model": name, "parents": m["provenance"], "inputs": inputs, "n_trials": len(m["raw"]),
        "attempted": m["attempted"], "mid_missing": m["missing"], "native_parity_max": m["native_parity_max"], "serial_parity_max": m["serial_parity_max"],
        "unprobed": m["unprobed"], "n_support": m["n_support"], "margin_gain_sesoi": margins, "tau_tie": m["taus"], "primary_k": pks, "toolkit_choices": choices,
        "timing": {"trial_loop_seconds": m["seconds"], "forward_evaluations": m["forwards"]}, "analysis": analysis}, default=S2._jsonable))
    summary = _summary(report)
    if ctx.phase == "dev":
        protocol = {"stage": "portable-edit", "smoke": ctx.smoke, "code_commit": ctx.git.get("commit"),
                    "source_run": ctx.run.path.as_posix(), "created_at": utc_now(), "config": cfg, "model": parents[0]["frozen_protocol"]["model"],
                    "parents": hashes, "toolkit_choices": choices, "margin_gain_sesoi": margins, "tau_tie": m["taus"]}
        frozen_protocol = seal_protocol(protocol)
        ctx.run.write_json("frozen_protocol.json", frozen_protocol)
        report["frozen_protocol_hash"] = frozen_protocol["protocol_hash"]
        return Outcome(status="FROZEN_AWAITING_APPROVAL", summary=summary, report=report, send_back=["frozen_protocol.json", "results.zip"])
    return Outcome(status="PASS", summary=summary, report=report, send_back=["results.zip"])


def _m(c: dict[str, Any] | None) -> str:
    if not c:
        return "n/a"
    return f"{c['estimate']:.3f}" if not c.get("ci95") else f"{c['estimate']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]"


def _summary(report: dict[str, Any]) -> str:
    a, tm = report["analysis"], report["timing"]
    lines = ["# A portable additive edit", "",
             f"`{report['model']}`, phase {report['phase']}: {report['n_trials']} trial-cells of {report['attempted']} over " + ", ".join(report["parents"]) + ". "
             f"{report['mid_missing']} without a stored MID set; {report['unprobed']} without a parity probe. "
             f"Parity with the parents' stored margins, inside the production batch: worst {report['native_parity_max']:.2g}. "
             f"Batched against serial: worst {report['serial_parity_max']:.2g}. Support prompts per trial: {report['n_support']}. "
             "Margin on the gain G (log-odds, derived on development trials): " + ", ".join(f"{k} {v:.3f}" for k, v in report["margin_gain_sesoi"].items()) + ". "
             f"Trial-loop time: {tm['trial_loop_seconds']:.0f} s, {tm['forward_evaluations']} edit evaluations.", "",
             "## Family (margin gain G; Holm across the checkpoint's members; the decomposition analysis's margin tests beside it)", "",
             "| Contrast | Adjusted verdict | Estimate [95%], unadjusted label, Holm | Margin / TOST / reversed, Holm p |", "|---|---|---|---|"]
    for k, v in a["family"].items():
        mt = "n/a" if not v else f"{v['p_margin_holm']:.3g} / {v['p_tost_holm']:.3g} / {v['p_reversed_holm']:.3g}"
        lines.append(f"| {k} | {v['adjusted_verdict'] if v else 'n/a'} | {M._ci(v)} | {mt} |")
    lines += ["", "## Readings of MID against the other signals (declared)", ""] + [f"- {k}: {v}" for k, v in a["readings"].items()]
    lines += ["", "## How often the toolkit chose the J-lens (frozen on development trials)", ""]
    lines += [f"- {k}: {v['chosen_jl']} of {v['relation_cells']} relation-cells; a contrast is zero by construction wherever it was not chosen"
              for k, v in a["toolkit_identity"].items()]
    lines += ["", "## Each policy at the primary k (pair means, 95% intervals; shares of all cohort trials; a tie is never a switch)", ""]
    for parent, table in a["policies"].items():
        for scope, entry in table.items():
            lines += [f"### {parent}, {scope}", "",
                      "| Policy | Portable G | Portable F | Donor | Source | Tie | Switch | Native G | Native switch | Edit size |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
            for n, e in entry.items():
                rho = "n/a" if e.get("rho") is None else f"{e['rho']:.3f}"
                x = e.get("portable") or e["reference"]
                head = n if "portable" in e else f"{n} (reference)"
                nat = f"{_m(e['native']['G'])} | {_m(e['native']['switch'])}" if "native" in e else " | "
                lines.append(f"| {head} | {_m(x['G'])} | {_m(x['F'])} | {_m(x['donor'])} | {_m(x['source'])} | {_m(x['tie'])} | {_m(x['switch'])} | {nat} | {rho} |")
            lines.append("")
    lines += ["## Secondary (unadjusted)", ""]
    for k, v in a["secondary"].items():
        lines.append(f"- {k}: " + (M._ci(v) if v and "label" in v else (f"{v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" if v and v.get("ci95") else "n/a")))
    lines += ["", "## Per k (pair means, descriptive)", ""]
    for parent, per in a["by_k"].items():
        lines.append(f"- {parent}: " + "; ".join(f"k = {k}: " + ", ".join(f"{n} G {x['G']:.2f}, switch {x['switch']:.2f}" for n, x in vals.items()
                                                                          if x["G"] is not None) for k, vals in per.items()))
    lines += ["", "## Next step", "", "Send back the files in the status line."]
    return "\n".join(lines) + "\n"
