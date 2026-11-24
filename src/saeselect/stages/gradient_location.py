"""``python -m saeselect gradient-location``: why integrated gradients' sets recover more.

    python -m saeselect gradient-location --config configs/extensions/gradient_location.yaml --phase dev --out runs/gradient-location-dev --device cuda
    python -m saeselect gradient-location --config configs/extensions/gradient_location.yaml --phase test --frozen runs/gradient-location-dev/frozen_protocol.json --out runs/gradient-location-test --device cuda

One run over the three checkpoints, at the shallowest concept cell of each factual Stage 2 run, on every stored trial at or
above the M2 floor. On every prompt the margin gradient is taken at the source (SRC, alpha = 0), at the path's midpoint (MID,
alpha = 1/2) and at the 16 midpoints of the straight path to the donor; IG is the mean of the 16 (the joint-selection run's definition). Each
signal's support score is ATP's formula with that gradient; its top-k set (the parent's primary k) is evaluated on the
evaluation prompt. The declared contrasts then run through the equal-size measurement (``equal_size.measure_trial``)
with the new sets injected beside the parent's stored ATP and JL-OUT sets. The 16 points' sets form a descriptive profile.

Gates: the integrated-gradients run's ATP parity on the recomputed in-context SRC M1 (exclusions listed; the run fails above the declared share);
the equal-size test's parity and coefficient-1 checks; the recomputed IG set against the integrated-gradients run's stored IG set of the same trial (development:
the bound is derived and frozen; test: checked).
"""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from saeselect import artifacts as A
from saeselect import signals as S
from saeselect.hooks import EditSpec
from saeselect.models import load_model
from saeselect.patching import as_ids, margin_gradient
from saeselect.provenance import EngineeringFailed, RunContractError, json_hash, seal_protocol, utc_now
from saeselect.results import write_results_zip
from saeselect.runner import Outcome, RunContext
from saeselect.stages import equal_size as E
from saeselect.stages import selection as S2
from saeselect.stages.joint_selection import Prompt, scores_from_gradient

NEW = ("SRC", "MID", "IG")


def point_scores(handle, pr: Prompt, layer: int, *, n_steps: int, mode: str, checkpointed: bool) -> dict[str, dict[int, float]]:
    """Scores from the gradient at the source, at the midpoint and at each of the n_steps path midpoints; IG is their mean
    (scores are linear in the gradient, so this equals the joint-selection run's score from the mean gradient)."""
    out: dict[str, dict[int, float]] = {}
    points = [("SRC", 0.0), ("MID", 0.5)] + [(f"P{j}", (j + 0.5) / n_steps) for j in range(n_steps)]
    for name, a in points:
        edit = None if a == 0.0 else EditSpec(layer=layer, positions=pr.positions, delta=a * pr.full)
        _, g = margin_gradient(handle, as_ids(pr.ids, handle.device), layer, pr.t.answers, readout=pr.readout, mode=mode,
                               checkpointed=checkpointed, edit=edit)
        out[name] = scores_from_gradient(pr, g[pr.positions])
    feats = out["P0"].keys()
    out["IG"] = {f: sum(out[f"P{j}"][f] for j in range(n_steps)) / n_steps for f in feats}
    return out


def _stored_ig(path: str | None) -> dict[tuple[str, str], dict[str, Any]]:
    """the integrated-gradients run's stored IG sets by (trial, cell)."""
    if not path:
        return {}
    with zipfile.ZipFile(path) as z:
        rows = [json.loads(x) for x in io.TextIOWrapper(z.open("trials.jsonl"), encoding="utf-8")]
    return {(r["trial"], f"{r['layer']}/{r['site']}"): r["ig"] for r in rows}


def _measure(ctx: RunContext, handle, p: dict[str, Any], cfg: dict[str, Any], cell: str, stored_ig: dict) -> dict[str, Any]:
    pf, key, data = p["frozen_protocol"], p["key"], p["data"]
    model_cfg = pf["model"]
    pcfg = pf.get("config_resolved") or S2._resolve(pf["config"])
    s0 = ctx.load_upstream(Path(pf["stage0_run"]) / "stage0_decisions.json")
    causal, grad_mode = s0.get("causal_mode", s0["precision_mode"]), s0.get("gradient_mode", s0["precision_mode"])
    checkpointed = s0.get("backward") == "checkpointed"
    strategy = {(True, True): "batched_suffix", (True, False): "batched", (False, True): "suffix", (False, False): "serial"}[
        (bool(s0["batching_allowed"]), bool(s0["suffix_caching_allowed"]))]
    batch_size = int(s0.get("batch_size", 8))
    pk, floor = int(pf["primary_k"]), pcfg["m2_min_full_gain"]
    n_steps = int(cfg["ig_steps"])
    contrasts = [tuple(c) for c in cfg["contrasts"]]
    fractions = [float(f) for f in cfg["fractions"]]
    trials: dict[str, S2.Trial] = {}
    for family in pf["relations"]:
        _, records = S2._load(Path(pcfg["data_dir"]), family, ctx.phase)
        for t in S2.build_trials(records, family):
            trials[t.key] = t
    layer, site = int(cell.split("/")[0]), cell.split("/")[1]
    cache = S2.PromptCache(handle, [layer], causal)
    u = s0["sae"][str(layer)]
    sae = A.load_sae_for(model_cfg, layer=layer, width=u["width"], l0=u["l0"], d_model=handle.d_model, suffix=u.get("suffix", ""),
                         device=ctx.device, convention=u.get("convention"), repo_id=u.get("repo_id"), revision=u.get("revision"))
    tol = float(pcfg["parity_probe"]["max_abs_margin_diff"])
    at_cell = {(r["pair"], r["direction"], r["template"]): r for r in data["rows"] if E._cell(r) == cell}
    todo = sorted((r for r in at_cell.values() if r["full_gain"] >= floor), key=lambda x: x["trial"])
    if ctx.limit is not None:
        keep = sorted({r["pair"] for r in todo})[: ctx.limit]
        todo = [r for r in todo if r["pair"] in keep]
    scores_cache: dict[str, dict[str, dict[int, float]]] = {}
    out_rows, excluded, ig_gaps = [], [], []
    parity_max, evaluations, seconds = 0.0, 0, 0.0

    def prompt(t):
        return Prompt(handle, sae, cache, t, layer, site, causal=causal, strategy=strategy, batch_size=batch_size)

    def scores_of(pr: Prompt) -> dict[str, dict[int, float]]:
        if pr.t.key not in scores_cache:
            scores_cache[pr.t.key] = point_scores(handle, pr, layer, n_steps=n_steps, mode=grad_mode, checkpointed=checkpointed)
        return scores_cache[pr.t.key]

    for r in todo:
        t0 = time.perf_counter()
        ev = prompt(trials[r["trial"]])
        effects = {int(f): v for f, v in r["effects"].items()}
        own = scores_of(ev)
        atp_m1 = S.ranking_metrics(own["SRC"], effects, ks=[])["M1"]
        stored = r["metrics"]["ATP@in"]["M1"]
        diff = 0.0 if atp_m1 is None and stored is None else abs((atp_m1 or 0.0) - (stored or 0.0))
        if diff > float(cfg["atp_parity_max_abs_m1"]):
            excluded.append({"parent": key, "trial": r["trial"], "cell": cell, "recomputed": atp_m1, "stored": stored})
            continue
        sup = [prompt(trials[at_cell[(r["pair"], r["direction"], tpl)]["trial"]]) for tpl in r["support_templates"]
               if (r["pair"], r["direction"], tpl) in at_cell]
        universe = sorted(set().union(*[set(x.pool) for x in sup])) if sup else []
        names = list(NEW) + [f"P{j}" for j in range(n_steps)]
        chosen = {n: ev.eff(S.select_top(S.support_scores(scores_of(x)[n] for x in sup), pk, universe)) for n in names}
        wanted = sorted({e for e in chosen.values() if e})
        res = dict(zip(wanted, ev.evaluate(wanted)))
        evaluations += len(wanted)
        m_clean, m_full = r["m"]["clean"], r["m"]["FULL"]
        sets = {}
        for n, e in chosen.items():
            margin = res[e].margin if e else m_clean
            sets[n] = {"active": list(e), "margin": margin, "F": S.recovery(margin, m_clean, m_full)}
        prev = stored_ig.get((r["trial"], cell))
        if prev is not None:
            ig_gaps.append(abs(sets["IG"]["F"] - prev["sets"][str(pk)]["F"]))
        r2 = {**r, "sets": {**r["sets"], **{n: {str(pk): sets[n]} for n in NEW}}}
        m = E.measure_trial(ev, r2, layer=layer, pk=pk, contrasts=contrasts, fractions=fractions, min_active=int(cfg["min_active"]), tol=tol)
        dt = time.perf_counter() - t0
        parity_max, evaluations, seconds = max(parity_max, m["parity"]), evaluations + m["evaluations"], seconds + dt
        out_rows.append({"parent": key, "trial": r["trial"], "relation": r["relation"], "pair": r["pair"], "template": r["template"],
                         "direction": r["direction"], "layer": layer, "site": site, "full_gain": r["full_gain"],
                         "m": {"clean": m_clean, "FULL": m_full}, "primary_k": pk, "seconds": dt, "atp_parity": diff,
                         "profile": {n: sets[n]["F"] for n in names}, **m})
    del sae, cache
    S2._free()
    return {"rows": out_rows, "excluded": excluded, "attempted": len(todo), "ig_gaps": ig_gaps, "parity_max": parity_max,
            "evaluations": evaluations, "seconds": seconds}


def profile(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, float | None]:
    """Descriptive: pair-mean F at the primary k of every point's set, SRC, MID and IG, and the stored ATP and JL-OUT."""
    names = list(rows[0]["profile"]) if rows else []
    out = {n: S2._pair_mean(rows, lambda r, n=n: r["profile"][n] if r["full_gain"] >= cfg["m2_min_full_gain"] else None) for n in names}
    for n in ("ATP", "JL-OUT"):
        out[n] = S2._pair_mean(rows, lambda r, n=n: r["fixed"][n]["F"] if r["full_gain"] >= cfg["m2_min_full_gain"] else None)
    return out


def run(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    if ctx.phase not in ("dev", "test"):
        raise RunContractError("gradient-location needs --phase dev or --phase test")
    if ctx.phase == "test" and json_hash(cfg) != json_hash(ctx.frozen["config"]):
        raise RunContractError("--config differs from the frozen protocol; a change needs an amendment")
    seed = int(cfg["seed"])
    parents = E._parents(ctx)
    cfg_f, cfg_n = {**cfg, "family": cfg["family_F"]}, {**cfg, "family": cfg["family_N"]}
    E.check_family(cfg_f, parents)
    E.check_family(cfg_n, parents)
    hashes = {p["key"]: p["frozen_protocol"]["protocol_hash"] for p in parents}
    if ctx.phase == "test" and ctx.frozen.get("parents") != hashes:
        raise RunContractError("the parents' protocols differ from the gradient-location run's frozen protocol")
    cells = {m["parent"]: m["cell"] for m in cfg["family_F"]}
    rows_by_parent, cfgs, timing = {}, {}, {"seconds": 0.0, "evaluations": 0}
    excluded, attempted, gaps, parity_max = [], 0, {}, 0.0
    for model in dict.fromkeys(p["model"] for p in parents):
        group = [p for p in parents if p["model"] == model]
        handle = load_model(group[0]["frozen_protocol"]["model"], device=ctx.device)
        for p in group:
            cfgs[p["key"]] = p["frozen_protocol"].get("config_resolved") or S2._resolve(p["frozen_protocol"]["config"])
            stored = _stored_ig((cfg.get("ig_results") or {}).get(p["key"], {}).get(ctx.phase))
            res = _measure(ctx, handle, p, cfg, cells[p["key"]], stored)
            rows_by_parent[p["key"]] = res["rows"]
            excluded += res["excluded"]
            attempted += res["attempted"]
            gaps[p["key"]] = float(np.mean(res["ig_gaps"])) if res["ig_gaps"] else None
            parity_max = max(parity_max, res["parity_max"])
            timing["seconds"] += res["seconds"]
            timing["evaluations"] += res["evaluations"]
        del handle
        S2._free()
    share = len(excluded) / attempted if attempted else 0.0
    if share > float(cfg["max_parity_exclusion_share"]):
        raise EngineeringFailed("parity", f"{len(excluded)} of {attempted} trials exceed the ATP parity bound", excluded[:20])
    if ctx.phase == "test":
        bound = float(ctx.frozen["ig_agreement_bound"])
        bad = {k: v for k, v in gaps.items() if v is not None and v > bound}
        if bad:
            raise EngineeringFailed("ig_agreement", f"recomputed IG differs from the integrated-gradients run's stored IG beyond {bound}: {bad}")

    all_rows = [r for rows in rows_by_parent.values() for r in rows]
    write_results_zip(ctx.run.path, {"trials.jsonl": "".join(json.dumps(x, sort_keys=True, default=S2._jsonable) + "\n" for x in all_rows)})
    predictions = (ctx.frozen or {}).get("predictions") if ctx.phase == "test" else None
    analysis = E.analyze(rows_by_parent, cfgs, cfg_f, predictions=predictions, seed=seed)
    analysis["family_N"] = E.analyze(rows_by_parent, cfgs, cfg_n, predictions=predictions, seed=seed)["family"]
    analysis["profile"] = {k: profile(v, cfgs[k]) for k, v in rows_by_parent.items()}
    report = json.loads(json.dumps({
        "phase": ctx.phase, "n_trials": len(all_rows), "parity_max": parity_max, "parity_excluded": excluded,
        "ig_agreement_mean_abs_F": gaps, "timing": timing, "analysis": analysis}, default=S2._jsonable))
    if ctx.phase == "dev":
        signs = E.derive_predictions(analysis)
        signs.update(E.derive_predictions({"family": analysis["family_N"], "contrasts": {}}))
        preds = ctx.derive("gradient_location.predictions", signs, procedure="the sign of each reported contrast's development estimate (0 counts as +1)",
                           inputs={"run": ctx.run.path.as_posix()}, numbers={"n_contrasts": len(signs)})
        known = [v for v in gaps.values() if v is not None]
        bound = ctx.derive("gradient_location.ig_agreement_bound", max(0.01, 2 * max(known)) if known else 0.01,
                           procedure="twice the largest per-parent mean |F| difference between the recomputed and the integrated-gradients run's stored IG set on "
                                     "development trials, at least 0.01", inputs={"gaps": gaps}, numbers={})
        protocol = {"stage": "gradient-location", "smoke": ctx.smoke, "code_commit": ctx.git.get("commit"),
                    "source_run": ctx.run.path.as_posix(), "created_at": utc_now(), "config": cfg, "parents": hashes,
                    "predictions": preds, "ig_agreement_bound": bound}
        frozen_protocol = seal_protocol(protocol)
        ctx.run.write_json("frozen_protocol.json", frozen_protocol)
        report["frozen_protocol_hash"] = frozen_protocol["protocol_hash"]
        return Outcome(status="FROZEN_AWAITING_APPROVAL", summary=_summary(report), report=report, send_back=["frozen_protocol.json", "results.zip"])
    return Outcome(status="PASS", summary=_summary(report), report=report, send_back=["results.zip"])


def _summary(report: dict[str, Any]) -> str:
    a, tm = report["analysis"], report["timing"]
    lines = ["# Why integrated gradients' sets recover more", "",
             f"Phase {report['phase']}: {report['n_trials']} trials. Gradients at the source (SRC), the midpoint (MID) and 16 path midpoints "
             "(IG = their mean); equal-size contrasts as the equal-size test. Parity worst "
             f"{report['parity_max']:.2g}; {len(report['parity_excluded'])} trials excluded beyond the ATP parity bound; recomputed IG against "
             f"the integrated-gradients run, mean |F| difference per parent: {report['ig_agreement_mean_abs_F']}. Timing: {tm['seconds']:.0f} s, {tm['evaluations']} evaluations.",
             "", "## Family on F (Holm across its members)", "", "| Contrast | Estimate [95%], label, Holm |", "|---|---|"]
    lines += [f"| {k} | {E._ci(v)} |" for k, v in a["family"].items()]
    lines += ["", "## Family on N (Holm across its members)", "", "| Contrast | Estimate [95%], label, Holm |", "|---|---|"]
    lines += [f"| {k} | {E._ci(v)} |" for k, v in a["family_N"].items()]
    lines += ["", "## Profile: F at the primary k by gradient location (pair means, descriptive)", ""]
    for parent, prof in a["profile"].items():
        lines.append(f"- {parent}: " + ", ".join(f"{n} {v:.3f}" for n, v in prof.items() if v is not None))
    lines += ["", "## Every other contrast (unadjusted)", ""] + [f"- {k}: {E._ci(v)}" for k, v in a["contrasts"].items()]
    lines += ["", "## Next step", "", "Send back the files in the status line."]
    return "\n".join(lines) + "\n"
