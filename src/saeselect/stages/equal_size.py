"""``python -m saeselect equal-size``: the equal-size test.

    python -m saeselect equal-size --config configs/extensions/equal_size.yaml --phase dev --out runs/equal-size-dev --device cuda
    python -m saeselect equal-size --config configs/extensions/equal_size.yaml --phase test --frozen runs/equal-size-dev/frozen_protocol.json \
        --out runs/equal-size-test --device cuda

One run covers every checkpoint and parent Stage 2 run declared in the config (each parent's own frozen model; no --model),
so the family is corrected across checkpoints. For every stored trial at or above the parent's M2 floor at every eligible
cell, and for each declared contrast a - b, both primary-k sets (their features active on the evaluation prompt) are scaled
to the same norm, f times the smaller set's (per contrast). At each f the scaled joint edit gives F, every
member's single edit at the same coefficient gives U (summed single effects over the full gain), and N = F - U; every
single-edit margin is saved. Exact delta-form edits with the SAE error term kept (rule 6), the parent's stored m_clean and
m_FULL, intended and realized norms recorded (rule 7).

Gates: every unscaled set reproduces its stored margin (parity); at f = 1 the smaller set (coefficient 1) reproduces its
stored U on the margin scale (the coefficient-1 check); in the test phase, the fixed-k contrast per cell reproduces the decomposition analysis's
stored per-cell values. Predictions: the development pass derives each reported contrast's predicted sign from its own
estimate (a [DERIVED] value) and freezes them; the test reads them from the frozen protocol and runs once.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from saeselect import artifacts as A
from saeselect import stats
from saeselect.analysis import rebuild as R
from saeselect.analysis import decomposition as D
from saeselect.hooks import EditSpec
from saeselect.models import load_model
from saeselect.provenance import EngineeringFailed, RunContractError, json_hash, seal_protocol, utc_now, verify_sealed_protocol
from saeselect.results import write_results_zip
from saeselect.runner import Outcome, RunContext
from saeselect.stages import selection as S2
from saeselect.stages.joint_selection import Prompt

QS = ("F", "U", "N")


QS = ("F", "U", "N")


def scales(norms: dict[str, float], fractions: list[float]) -> dict[str, dict[str, float]]:
    """Per fraction f, each set's coefficient f * min(norms) / norm, so every scaled set has the same norm."""
    r = min(norms.values())
    return {str(f): {n: f * r / v for n, v in norms.items()} for f in fractions}


def split(margin: float, single_margins: list[float], m_clean: float, m_full: float) -> dict[str, float] | None:
    """F, U and N = F - U of one edit from its joint margin and its members' single margins (unsquared)."""
    gain = m_full - m_clean
    if not gain:
        return None
    f = (margin - m_clean) / gain
    u = sum(m - m_clean for m in single_margins) / gain
    return {"F": f, "U": u, "N": f - u}


def _set_delta(p: Prompt, feats: tuple[int, ...]) -> torch.Tensor:
    c = torch.as_tensor([p.col[f] for f in feats], dtype=torch.long, device=p.da.device)
    return p.da.index_select(1, c).float() @ p.W.index_select(0, c).float()


def _single_delta(p: Prompt, f: int) -> torch.Tensor:
    j = p.col[f]
    return p.da[:, j:j + 1].float() @ p.W[j:j + 1].float()


# --------------------------------------------------------------------------
# Family tests shared with the integrated-gradients run: the paper's verdict rule, Holm against 0, and the decomposition analysis's margin tests on the same resamples
# --------------------------------------------------------------------------


def family_test(rows, value, *, sesoi: float, cfg: dict[str, Any], seed: int, sign: int) -> dict[str, Any] | None:
    """A per-trial value averaged within pairs, cluster bootstrap within relation, the three-way verdict, and from the same
    resamples the one-sided p of the margin, the TOST p and the one-sided p of the reversed sign (the decomposition analysis)."""
    values, _, strata = S2._cluster_means(rows, value)
    if len(values) < 2:
        return None
    b_ = cfg["analysis"]["bootstrap"]
    res = stats.cluster_bootstrap(values, n_resamples=b_["n_resamples"], seed=seed, strata=strata)
    v = stats.verdict(res, sesoi=sesoi, predicted_sign=sign, level=b_["level"], tost_level=b_["tost_level"])
    p_m, p_e, p_w = D._tails(res.samples, sesoi, sign)
    return {"estimate": v.estimate, "ci95": list(v.ci95), "ci90": list(v.ci90), "p": v.p_value, "label": v.label, "n_pairs": len(values),
            "better": v.better, "equivalent": v.equivalent, "worse": v.worse, "practically_better": v.practically_better,
            "predicted_sign": sign, "p_margin": p_m, "p_tost": p_e, "p_reversed": p_w, "_verdict": v}


def correct_family(family: dict[str, Any], *, holm_alpha: float, margin_alpha: float, tost_alpha: float) -> None:
    """Holm against 0 (the paper's rule) and, beside it, Holm on the margin, TOST and reversed-sign p (the decomposition analysis), across the family."""
    S2._holm(family, holm_alpha)
    names = [n for n, v in family.items() if v is not None]
    if not names:
        return
    adj = {key: stats.holm([family[n][key] for n in names]) for key in ("p_margin", "p_tost", "p_reversed")}
    for i, n in enumerate(names):
        family[n].update(p_margin_holm=float(adj["p_margin"][i]), p_tost_holm=float(adj["p_tost"][i]),
                         p_reversed_holm=float(adj["p_reversed"][i]),
                         practically_better_adjusted=bool(adj["p_margin"][i] < margin_alpha),
                         equivalent_adjusted=bool(adj["p_tost"][i] < tost_alpha),
                         worse_adjusted=bool(adj["p_reversed"][i] < margin_alpha))


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


def covariates(p: Prompt, feats: tuple[int, ...], delta) -> dict[str, float]:
    """Descriptive: the set delta's cosine with the full patch's delta, and how evenly its norm spreads over its members
    ((sum n_i)^2 / (k sum n_i^2), 1 when even)."""
    full = p.full.to(delta.device)
    cos = float((delta * full).sum() / (delta.norm() * full.norm())) if float(delta.norm()) and float(full.norm()) else None
    n = np.array([float(_single_delta(p, f).norm()) for f in feats])
    even = float(n.sum() ** 2 / (len(n) * (n ** 2).sum())) if len(n) and (n ** 2).sum() else None
    return {"cos_full": cos, "evenness": even}


def measure_trial(ev: Prompt, r: dict[str, Any], *, layer: int, pk: int, contrasts: list[tuple[str, str]], fractions: list[float],
                  min_active: int, tol: float) -> dict[str, Any]:
    """One trial at one cell: parity of every unscaled set, then each contrast at each fraction."""
    m_clean, m_full, gain = r["m"]["clean"], r["m"]["FULL"], r["full_gain"]
    names = sorted({n for c in contrasts for n in c})
    sets = {n: ev.eff(r["sets"][n][str(pk)]["active"]) for n in names}
    evaluations, parity = 0, 0.0
    for n in names:  # parity: every unscaled set reproduces its stored margin
        if not sets[n]:
            continue
        got = ev.evaluate([sets[n]])[0].margin
        evaluations += 1
        d = abs(got - r["sets"][n][str(pk)]["margin"])
        parity = max(parity, d)
        if d > tol:
            raise EngineeringFailed("parity", f"{r['trial']} {n}: re-evaluated {got:.6g}, stored {r['sets'][n][str(pk)]['margin']:.6g} (tolerance {tol})")
    eff = r["effects"]
    fixed = {}
    for n in names:
        u = sum(float(eff.get(str(f), 0.0)) for f in sets[n]) / gain if gain else None
        f_ = r["sets"][n][str(pk)]["F"]
        fixed[n] = {"F": f_, "U": u, "N": None if f_ is None or u is None else f_ - u, "n_active": len(sets[n])}
    out: dict[str, Any] = {"parity": parity, "fixed": fixed, "contrasts": {}}
    for a, b in contrasts:
        key = f"{a} - {b}"
        if min(len(sets[a]), len(sets[b])) < min_active:
            out["contrasts"][key] = None
            continue
        deltas = {n: _set_delta(ev, sets[n]) for n in (a, b)}
        norms = {n: float(d.norm()) for n, d in deltas.items()}
        entry: dict[str, Any] = {"norms": norms, "shrunk": a if norms[a] > norms[b] else b,
                                 "covariates": {n: covariates(ev, sets[n], deltas[n]) for n in (a, b)}, "scaled": {}}
        for f, coef in scales(norms, fractions).items():
            per: dict[str, Any] = {}
            for n in (a, b):
                specs = [[EditSpec(layer=layer, positions=ev.positions, delta=coef[n] * deltas[n])]]
                specs += [[EditSpec(layer=layer, positions=ev.positions, delta=coef[n] * _single_delta(ev, i))] for i in sets[n]]
                res = ev.ev.evaluate(specs)
                evaluations += len(specs)
                singles = [x.margin for x in res[1:]]
                per[n] = {**(split(res[0].margin, singles, m_clean, m_full) or {}), "coef": coef[n], "target_norm": coef[n] * norms[n],
                          "intended_norm": res[0].intended_norm, "realized_norm": res[0].realized_norm, "joint_margin": res[0].margin,
                          "single_margins": singles, "single_features": list(sets[n])}
                if coef[n] == 1.0:  # the coefficient-1 check : each single effect against its stored one, per edit
                    for i, mg in zip(sets[n], singles):
                        d = abs((mg - m_clean) - float(eff.get(str(i), 0.0)))
                        if d > tol:
                            raise EngineeringFailed("coefficient_1", f"{r['trial']} {key} {n}: feature {i} at coefficient 1 has effect "
                                                                     f"{mg - m_clean:.6g}, stored {float(eff.get(str(i), 0.0)):.6g} (tolerance {tol})")
            entry["scaled"][f] = per
        out["contrasts"][key] = entry
    out["evaluations"] = evaluations
    return out


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def _cell(r: dict[str, Any]) -> str:
    return f"{r['layer']}/{r['site']}"


def contrast_value(key: str, budget: str, q: str, floor: float):
    """Per-trial a - b on q at a budget ('fixed' or a fraction), None when not measured or below the floor."""
    a, b = key.split(" - ")

    def get(r):
        if r["full_gain"] < floor:
            return None
        if budget == "fixed":  # on the same trials as the scaled contrast
            if not r["contrasts"].get(key):
                return None
            x, y = r["fixed"][a][q], r["fixed"][b][q]
        else:
            c = r["contrasts"].get(key)
            if not c:
                return None
            x, y = c["scaled"][budget][a].get(q), c["scaled"][budget][b].get(q)
        return None if x is None or y is None else x - y
    return get


def reported_keys(rows_by_parent: dict[str, list[dict[str, Any]]], contrasts: list[str], budgets: list[str]) -> list[tuple[str, ...]]:
    """(parent, cell, contrast, budget, quantity) for every reported contrast."""
    keys = []
    for parent, rows in rows_by_parent.items():
        for cell in sorted({_cell(r) for r in rows}):
            for c in contrasts:
                for bud in budgets:
                    for q in QS:
                        keys.append((parent, cell, c, bud, q))
    return keys


def kstr(k: tuple[str, ...]) -> str:
    return " | ".join(k)


def analyze(rows_by_parent, cfgs: dict[str, dict[str, Any]], cfg: dict[str, Any], *, predictions: dict[str, int] | None,
            seed: int) -> dict[str, Any]:
    """Every reported contrast with its three-way label (predicted sign from the frozen predictions, +1 before the freeze);
    the declared family, Holm-corrected across its members with the decomposition analysis's margin tests beside it; descriptive strata and
    covariates."""
    contrasts = [f"{a} - {b}" for a, b in cfg["contrasts"]]
    budgets = ["fixed"] + [str(float(f)) for f in cfg["fractions"]]
    out: dict[str, Any] = {"contrasts": {}, "family": {}, "strata": {}, "covariates": {}}
    family_keys = {kstr((m["parent"], m["cell"], m["contrast"], str(float(m["fraction"])), m["quantity"])) for m in cfg["family"]}
    for key in reported_keys(rows_by_parent, contrasts, budgets):
        parent, cell, c, bud, q = key
        pcfg = cfgs[parent]
        rows = [r for r in rows_by_parent[parent] if _cell(r) == cell]
        sign = (predictions or {}).get(kstr(key), 1)
        res = family_test(rows, contrast_value(c, bud, q, pcfg["m2_min_full_gain"]), sesoi=pcfg["analysis"]["sesoi"]["M2"], cfg=pcfg,
                          seed=S2._hseed(seed, *key), sign=sign)
        if kstr(key) in family_keys:
            out["family"][kstr(key)] = res
        else:
            out["contrasts"][kstr(key)] = res
    correct_family(out["family"], holm_alpha=float(cfg["holm_alpha"]), margin_alpha=float(cfg["margin_alpha"]),
                   tost_alpha=float(cfg["tost_alpha"]))
    for parent, rows in rows_by_parent.items():  # descriptive strata and covariates at f = 1
        floor = cfgs[parent]["m2_min_full_gain"]
        for cell in sorted({_cell(r) for r in rows}):
            sub = [r for r in rows if _cell(r) == cell]
            for c in contrasts:
                a, b = c.split(" - ")
                f1 = str(1.0)
                base = contrast_value(c, f1, "N", floor)
                strata = {
                    f"{a} shrunk": lambda r, base=base, a=a, c=c: base(r) if r["contrasts"].get(c) and r["contrasts"][c]["shrunk"] == a else None,
                    f"{b} shrunk": lambda r, base=base, b=b, c=c: base(r) if r["contrasts"].get(c) and r["contrasts"][c]["shrunk"] == b else None,
                    "same active count": lambda r, base=base, a=a, b=b: base(r) if r["fixed"][a]["n_active"] == r["fixed"][b]["n_active"] else None,
                }
                out["strata"][f"{parent} | {cell} | {c}"] = {s: S2._mean_ci(sub, fn, cfgs[parent], S2._hseed(seed, "stratum", parent, cell, c, s))
                                                             for s, fn in strata.items()}
                cov = {}
                for n in (a, b):
                    for v in ("cos_full", "evenness"):
                        cov[f"{n} {v}"] = S2._pair_mean(sub, lambda r, n=n, v=v, c=c: (r["contrasts"][c]["covariates"][n][v]
                                                                                       if r["contrasts"].get(c) and r["full_gain"] >= floor else None))
                out["covariates"][f"{parent} | {cell} | {c}"] = cov
    return S2._strip(out)


def reproduction(rows: list[dict[str, Any]], pcfg: dict[str, Any], decomp: dict[str, Any], key: str, tol: float) -> list[str]:
    """The fixed-k contrast ATP - JL-OUT per cell, pair means over trials at or above the floor, against the decomposition analysis's stored values."""
    bad = []
    floor = pcfg["m2_min_full_gain"]
    for cell in sorted({_cell(r) for r in rows}):
        sub = [r for r in rows if _cell(r) == cell]
        vals, _, _ = S2._cluster_means(sub, lambda r: (r["fixed"]["ATP"]["F"] - r["fixed"]["JL-OUT"]["F"]) if r["full_gain"] >= floor else None)
        stored = ((decomp["runs"].get(key) or {}).get("decomposition") or {}).get(cell, {}).get("ATP - JL-OUT", {}).get("F", {}).get("estimate")
        if stored is None:
            bad.append(f"{key} {cell}: no the decomposition analysis value")
        elif not vals or abs(float(np.mean(vals)) - stored) > tol:
            bad.append(f"{key} {cell}: fixed-k ATP - JL-OUT {float(np.mean(vals)) if vals else None!r}, the decomposition analysis {stored!r}")
    return bad


def derive_predictions(analysis: dict[str, Any]) -> dict[str, int]:
    """[DERIVED] Each reported contrast's predicted sign: the sign of its development estimate (0 counts as +1)."""
    out = {}
    for group in ("family", "contrasts"):
        for k, v in analysis[group].items():
            if v is not None:
                out[k] = 1 if v["estimate"] >= 0 else -1
    return out


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------


MODEL_KEYS = ("name", "repo_id", "revision")


def _parents(ctx: RunContext) -> list[dict[str, Any]]:
    """Every declared parent with its sealed frozen protocol and its run of this phase, read and checked before any model
    loads (phase, provenance, stored rows). The parents of one checkpoint must share its weights (name, repository,
    revision); other model-config fields may differ by when each parent froze."""
    out = []
    for model, entries in ctx.config["parents"].items():
        for e in entries:
            frozen = json.loads(Path(e["frozen"]).read_text(encoding="utf-8"))
            verify_sealed_protocol(frozen)
            run_dir = Path(e["dev_run"] if ctx.phase == "dev" else e["test_run"])
            data = R.read_run(run_dir)
            if data["protocol"].get("phase") != ctx.phase:
                raise RunContractError(f"{run_dir} is a {data['protocol'].get('phase')} run; the {ctx.phase} phase reads the parent's {ctx.phase} run")
            prov, flags = R.provenance(data, frozen, Path(e["frozen"]))
            ctx.flags.extend(f"parent {run_dir.as_posix()}: {f}" for f in flags if "a dev run" not in f)
            out.append({**e, "model": model, "frozen_protocol": frozen, "run_dir": run_dir, "data": data, "prov": prov})
    for model in dict.fromkeys(p["model"] for p in out):
        group = [p for p in out if p["model"] == model]
        first = group[0]["frozen_protocol"]["model"]
        for p in group:
            for k in MODEL_KEYS:
                if p["frozen_protocol"]["model"].get(k) != first.get(k):
                    raise RunContractError(f"{model}: parent {p['key']} has model {k} {p['frozen_protocol']['model'].get(k)!r}, not {first.get(k)!r}")
    return out


def check_family(cfg: dict[str, Any], parents: list[dict[str, Any]]) -> None:
    """Every declared family member names a parent, one of its eligible cells, a declared contrast, fraction and quantity."""
    cells = {p["key"]: set(p["frozen_protocol"]["eligible_cells"]) for p in parents}
    contrasts = {f"{a} - {b}" for a, b in cfg["contrasts"]}
    fractions = {float(f) for f in cfg["fractions"]}
    for m in cfg["family"]:
        ok = (m["parent"] in cells and m["cell"] in cells[m["parent"]] and m["contrast"] in contrasts
              and float(m["fraction"]) in fractions and m["quantity"] in QS)
        if not ok:
            raise RunContractError(f"family member {m} does not name a declared parent, eligible cell, contrast, fraction and quantity")


def stored_reproduction(p: dict[str, Any], decomp: dict[str, Any], tol: float) -> list[str]:
    """the decomposition analysis's per-cell fixed-k contrast ATP - JL-OUT, recomputed from the parent's stored rows before any model loads."""
    pf = p["frozen_protocol"]
    pcfg = pf.get("config_resolved") or S2._resolve(pf["config"])
    pk = str(int(pf["primary_k"]))
    rows = [{"pair": r["pair"], "relation": r["relation"], "layer": r["layer"], "site": r["site"], "full_gain": r["full_gain"],
             "fixed": {n: {"F": r["sets"][n][pk]["F"]} for n in ("ATP", "JL-OUT")}} for r in p["data"]["rows"]]
    return reproduction(rows, pcfg, decomp, p["decomposition_key"], tol)


def _free_report() -> float | None:
    """Free cached GPU memory and return what is still allocated, in GiB (None without a GPU)."""
    S2._free()
    try:
        import torch
        return float(torch.cuda.memory_allocated()) / 2**30 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 -- a memory reading never stops a run
        return None


def _measure_parent(ctx: RunContext, handle, p: dict[str, Any], cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], float, int, float]:
    """Every trial at or above the floor at every eligible cell of one parent; the SAEs load with the parent's own model config.
    Scoped in a function so its prompts and caches are released when it returns."""
    pf, key, data = p["frozen_protocol"], p["key"], p["data"]
    model_cfg = pf["model"]
    pcfg = pf.get("config_resolved") or S2._resolve(pf["config"])
    s0 = ctx.load_upstream(Path(pf["stage0_run"]) / "stage0_decisions.json")
    causal = s0.get("causal_mode", s0["precision_mode"])
    strategy = {(True, True): "batched_suffix", (True, False): "batched", (False, True): "suffix", (False, False): "serial"}[
        (bool(s0["batching_allowed"]), bool(s0["suffix_caching_allowed"]))]
    batch_size = int(s0.get("batch_size", 8))
    pk, floor = int(pf["primary_k"]), pcfg["m2_min_full_gain"]
    contrasts = [tuple(c) for c in cfg["contrasts"]]
    fractions = [float(f) for f in cfg["fractions"]]
    trials: dict[str, S2.Trial] = {}
    for family in pf["relations"]:
        _, records = S2._load(Path(pcfg["data_dir"]), family, ctx.phase)
        for t in S2.build_trials(records, family):
            trials[t.key] = t
    cells = list(pf["eligible_cells"])
    cache = S2.PromptCache(handle, sorted({int(c.split("/")[0]) for c in cells}), causal)
    tol = float(pcfg["parity_probe"]["max_abs_margin_diff"])
    out_rows: list[dict[str, Any]] = []
    parity_max, evaluations, seconds = 0.0, 0, 0.0
    for cell in cells:
        layer, site = int(cell.split("/")[0]), cell.split("/")[1]
        u = s0["sae"][str(layer)]
        sae = A.load_sae_for(model_cfg, layer=layer, width=u["width"], l0=u["l0"], d_model=handle.d_model, suffix=u.get("suffix", ""),
                             device=ctx.device, convention=u.get("convention"), repo_id=u.get("repo_id"), revision=u.get("revision"))
        at = [r for r in data["rows"] if _cell(r) == cell and r["full_gain"] >= floor]
        if ctx.limit is not None:
            keep = sorted({r["pair"] for r in at})[: ctx.limit]
            at = [r for r in at if r["pair"] in keep]
        for r in at:
            t0 = time.perf_counter()
            ev = Prompt(handle, sae, cache, trials[r["trial"]], layer, site, causal=causal, strategy=strategy, batch_size=batch_size)
            m = measure_trial(ev, r, layer=layer, pk=pk, contrasts=contrasts, fractions=fractions, min_active=int(cfg["min_active"]),
                              tol=tol)
            dt = time.perf_counter() - t0
            parity_max, evaluations, seconds = max(parity_max, m["parity"]), evaluations + m["evaluations"], seconds + dt
            out_rows.append({"parent": key, "trial": r["trial"], "relation": r["relation"], "pair": r["pair"], "template": r["template"],
                             "direction": r["direction"], "layer": layer, "site": site, "full_gain": r["full_gain"],
                             "m": {"clean": r["m"]["clean"], "FULL": r["m"]["FULL"]}, "primary_k": pk, "seconds": dt, **m})
            del ev
        del sae
        S2._free()
    del cache
    return out_rows, parity_max, evaluations, seconds


def run(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    if ctx.phase not in ("dev", "test"):
        raise RunContractError("equal-size needs --phase dev or --phase test")
    if ctx.phase == "test" and json_hash(cfg) != json_hash(ctx.frozen["config"]):
        raise RunContractError("--config differs from the frozen protocol; a change needs an amendment")
    seed = int(cfg["seed"])
    parents = _parents(ctx)  # every cheap check before any model loads
    check_family(cfg, parents)
    hashes = {p["key"]: p["frozen_protocol"]["protocol_hash"] for p in parents}
    if ctx.phase == "test":
        if ctx.frozen.get("parents") != hashes:
            raise RunContractError("the parents' protocols differ from the equal-size test's frozen protocol")
        if cfg.get("decomposition_report"):
            decomp = json.loads(Path(cfg["decomposition_report"]).read_text(encoding="utf-8"))
            bad = [b for p in parents if p.get("decomposition_key") for b in stored_reproduction(p, decomp, float(cfg["reproduction_tolerance"]))]
            if bad:
                raise EngineeringFailed("reproduction", f"{len(bad)} cells differ from the decomposition analysis's stored values", bad[:20])
    rows_by_parent: dict[str, list[dict[str, Any]]] = {}
    cfgs = {p["key"]: p["frozen_protocol"].get("config_resolved") or S2._resolve(p["frozen_protocol"]["config"]) for p in parents}
    parity_max, evaluations, seconds, memory = 0.0, 0, 0.0, {}
    for model in dict.fromkeys(p["model"] for p in parents):
        group = [p for p in parents if p["model"] == model]
        handle = load_model(group[0]["frozen_protocol"]["model"], device=ctx.device)
        for p in group:
            rows, par, n_ev, sec = _measure_parent(ctx, handle, p, cfg)
            rows_by_parent[p["key"]] = rows
            parity_max, evaluations, seconds = max(parity_max, par), evaluations + n_ev, seconds + sec
        del handle
        memory[model] = _free_report()  # GiB still allocated after the checkpoint is released

    all_rows = [r for rows in rows_by_parent.values() for r in rows]
    write_results_zip(ctx.run.path, {"trials.jsonl": "".join(json.dumps(x, sort_keys=True, default=S2._jsonable) + "\n" for x in all_rows)})
    predictions = (ctx.frozen or {}).get("predictions") if ctx.phase == "test" else None
    analysis = analyze(rows_by_parent, cfgs, cfg, predictions=predictions, seed=seed)
    provenance = {p["key"]: {"run": p["run_dir"].as_posix(), "parent_protocol_hash": p["frozen_protocol"]["protocol_hash"], **p["prov"]}
                  for p in parents}
    report = json.loads(json.dumps({
        "phase": ctx.phase, "parents": provenance, "n_trials": len(all_rows), "parity_max": parity_max,
        "memory_after_free_gib": memory,
        "timing": {"seconds": seconds, "evaluations": evaluations, "seconds_per_evaluation": seconds / evaluations if evaluations else None},
        "analysis": analysis}, default=S2._jsonable))
    if ctx.phase == "dev":
        signs = derive_predictions(analysis)
        dev_values = {k: {"estimate": v["estimate"], "ci95": v["ci95"]} for g in ("family", "contrasts") for k, v in analysis[g].items() if v}
        preds = ctx.derive("equal_size.predictions", signs,
                           procedure="the sign of each reported contrast's development estimate (0 counts as +1)",
                           inputs={"run": ctx.run.path.as_posix()}, numbers={"n_contrasts": len(signs)})
        protocol = {"stage": "equal-size", "smoke": ctx.smoke, "code_commit": ctx.git.get("commit"),
                    "source_run": ctx.run.path.as_posix(), "created_at": utc_now(), "config": cfg, "parents": hashes,
                    "predictions": preds, "development_values": dev_values}
        frozen_protocol = seal_protocol(protocol)
        ctx.run.write_json("frozen_protocol.json", frozen_protocol)
        report["frozen_protocol_hash"] = frozen_protocol["protocol_hash"]
        return Outcome(status="FROZEN_AWAITING_APPROVAL", summary=_summary(report, cfg), report=report, send_back=["frozen_protocol.json", "results.zip"])
    return Outcome(status="PASS", summary=_summary(report, cfg), report=report, send_back=["results.zip"])


def _ci(c: dict[str, Any] | None) -> str:
    if not c:
        return "n/a"
    sign = "+" if c.get("predicted_sign", 1) > 0 else "-"
    s = f"{c['estimate']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] {c['label']} (predicted {sign})"
    if c.get("p_holm") is not None:
        s += f", Holm p {c['p_holm']:.3g}"
    return s


def _summary(report: dict[str, Any], cfg: dict[str, Any]) -> str:
    a, tm = report["analysis"], report["timing"]
    spe = tm["seconds_per_evaluation"]
    lines = ["# The equal-size test", "",
             f"Phase {report['phase']}: {report['n_trials']} trial-cells over " + ", ".join(report["parents"]) + ". Both primary-k sets of "
             "each contrast scaled to the same norm, f times the smaller set's; F from the joint edit, U from the members' single edits "
             "at the same coefficient, N = F - U. Pair means, 95% cluster bootstrap within relation, three-way labels against the M2 "
             "SESOI; the family Holm-corrected across its members, the decomposition analysis's margin tests beside it. Predicted signs: "
             + ("derived from this development pass and frozen." if report["phase"] == "dev" else "the frozen protocol's."), "",
             f"Parity: worst margin difference {report['parity_max']:.2g}. Timing: {tm['seconds']:.0f} s, {tm['evaluations']} forward evaluations"
             + (f", {spe:.3f} s each." if spe else "."), "", "## Family", "",
             "| Parent, cell, contrast, f, quantity | Estimate [95%], label, Holm | Margin / TOST / reversed, Holm p |", "|---|---|---|"]
    for k, v in a["family"].items():
        mt = "n/a" if not v else f"{v['p_margin_holm']:.3g} / {v['p_tost_holm']:.3g} / {v['p_reversed_holm']:.3g}"
        lines.append(f"| {k} | {_ci(v)} | {mt} |")
    lines += ["", "## Every other contrast (unadjusted)", "", "| Parent, cell, contrast, budget, quantity | Estimate [95%], label |", "|---|---|"]
    lines += [f"| {k} | {_ci(v)} |" for k, v in a["contrasts"].items()]
    lines += ["", "## What this permits", "", "Read against the declared readings. Development results only fix the "
              "predicted signs; the test is read once.", "", "## Next step", "", "Send back the files in the status line."]
    return "\n".join(lines) + "\n"
