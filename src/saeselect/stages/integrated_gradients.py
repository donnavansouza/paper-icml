"""``python -m saeselect integrated-gradients``: integrated gradients as a full selection signal.

    python -m saeselect integrated-gradients --config configs/extensions/integrated_gradients.yaml --model configs/models/<model>.yaml --phase dev --out runs/integrated-gradients-dev-<m> --device cuda
    python -m saeselect integrated-gradients --config configs/extensions/integrated_gradients.yaml --phase test --frozen runs/integrated-gradients-dev-<m>/frozen_protocol.json \
        --out runs/integrated-gradients-test-<m> --device cuda

For one checkpoint, over every parent Stage 2 run declared for it (factual relations and new tasks), at every eligible cell
and on every stored trial at or above the M2 floor: IG scores each pool feature by Sum_p delta a_i(p) * (gbar(p) . d_i), gbar
the mean gradient of the margin at the n_steps midpoints of the straight path from the source to the donor residual (the joint-selection run's
definition), on the trial's support prompts (support score as ATP's) and on the evaluation prompt (IG@in). IG's top-k sets
over the parent's k grid are evaluated on the evaluation prompt (exact FP32 delta-form edits, error term kept) and compared
with the parent's stored signals on the same trials. Parity: the alpha = 0 gradient reproduces the stored in-context ATP M1
within the declared parity bound.

The development pass chooses, per relation and cell, the best signal of the toolkit {NORM, ATP, IG} and of the same toolkit
with JL-OUT (the new-task runs's rule), and freezes the choices; the test compares them on the held-out trials once.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from saeselect import artifacts as A
from saeselect import signals as S
from saeselect.analysis import rebuild as R
from saeselect.models import load_model
from saeselect.patching import as_ids, margin_gradient
from saeselect.provenance import EngineeringFailed, RunContractError, json_hash, seal_protocol, utc_now, verify_sealed_protocol
from saeselect.results import write_results_zip
from saeselect.runner import Outcome, RunContext
from saeselect.stages import selection as S2
from saeselect.stages.equal_size import _cell, correct_family, family_test
from saeselect.stages.joint_selection import Prompt, path_gradient, scores_from_gradient


def _parents(ctx: RunContext) -> tuple[str, list[dict[str, Any]]]:
    named = ctx.model_config if ctx.phase == "dev" else (ctx.frozen or {}).get("model")
    if named is None:
        raise RunContractError("integrated-gradients needs --model configs/models/<model>.yaml on dev (the test takes it from the frozen protocol)")
    name = named["name"]
    entries = (ctx.config.get("parents") or {}).get(name)
    if not entries:
        raise RunContractError(f"configs: no parents for {name}")
    out = []
    for e in entries:
        frozen = json.loads(Path(e["frozen"]).read_text(encoding="utf-8"))
        verify_sealed_protocol(frozen)
        for k in ("name", "repo_id", "revision"):
            if named.get(k) != frozen["model"].get(k):
                raise RunContractError(f"{name}: --model {k} {named.get(k)!r} is not the parent's {frozen['model'].get(k)!r} ({e['frozen']})")
        run_dir = Path(e["dev_run"] if ctx.phase == "dev" else e["test_run"])
        data = R.read_run(run_dir)  # read and checked before the model loads
        if data["protocol"].get("phase") != ctx.phase:
            raise RunContractError(f"{run_dir} is a {data['protocol'].get('phase')} run; the {ctx.phase} phase reads the parent's {ctx.phase} run")
        prov, flags = R.provenance(data, frozen, Path(e["frozen"]))
        ctx.flags.extend(f"parent {run_dir.as_posix()}: {f}" for f in flags if "a dev run" not in f)
        out.append({**e, "frozen_protocol": frozen, "run_dir": run_dir, "data": data, "prov": prov})
    return name, out


def augmented(r: dict[str, Any], ig: dict[str, Any], names: list[str], signal: str = "IG") -> dict[str, Any]:
    """A parent row reduced to what the analysis reads, with the gradient signal's sets added beside the stored ones."""
    full = (r.get("ref_norms") or {}).get("FULL", [None, None])[1]

    def entry(v):  # F and the edit size (realized norm over the full patch's)
        return {"F": v["F"], "rho": v["norms"][1] / full if full and v.get("norms") else None}

    return {"trial": r["trial"], "relation": r["relation"], "pair": r["pair"], "layer": r["layer"], "site": r["site"],
            "full_gain": r["full_gain"], "full_norm": full,
            "sets": {**{n: {k: entry(v) for k, v in r["sets"][n].items()} for n in names}, signal: {k: entry(v) for k, v in ig["sets"].items()}},
            "metrics": {**{n: r["metrics"][n]["M1"] for n in names if n in r["metrics"]}, signal: ig["M1"], f"{signal}@in": ig["M1_in"]}}


def analyze(rows: dict[str, list[dict[str, Any]]], cfgs: dict[str, dict[str, Any]], pks: dict[str, int], cfg: dict[str, Any], *,
            choices: dict[str, Any], seed: int) -> dict[str, Any]:
    """The declared family per checkpoint (Holm across its members, the decomposition analysis's margin tests beside it), per-cell and ranking
    secondaries, and descriptive recovery of every signal per k."""
    fam_spec, out = cfg["family"], {"family": {}, "secondary": {}, "by_k": {}}
    for parent, sub in rows.items():
        pcfg, pk = cfgs[parent], pks[parent]
        floor, sesoi = pcfg["m2_min_full_gain"], pcfg["analysis"]["sesoi"]

        def f_diff(a, b, k=pk, cell=None):
            def get(r):
                if r["full_gain"] < floor or (cell and _cell(r) != cell):
                    return None
                x, y = S2._F_at(r, a, k), S2._F_at(r, b, k)
                return None if x is None or y is None else x - y
            return get

        def m1_diff(a, b):
            def get(r):
                x, y = r["metrics"].get(a), r["metrics"].get(b)
                return None if x is None or y is None else x - y
            return get

        for a, b in fam_spec["contrasts"]:
            out["family"][f"{parent} | {a} - {b} (F at k = {pk})"] = family_test(
                sub, f_diff(a, b), sesoi=sesoi["M2"], cfg=pcfg, seed=S2._hseed(seed, parent, a, b), sign=1)
        ch = choices.get(parent) or {}

        def tk(r, ch=ch):
            c = ch.get(r["relation"], {}).get(_cell(r))
            if r["full_gain"] < floor or not c:
                return None
            x, y = S2._F_at(r, c["with_jl"], pk), S2._F_at(r, c["base"], pk)
            return None if x is None or y is None else x - y
        out["family"][f"{parent} | toolkit with JL-OUT - without (F at k = {pk})"] = family_test(
            sub, tk, sesoi=sesoi["M2"], cfg=pcfg, seed=S2._hseed(seed, parent, "toolkit"), sign=1)
        for cell in sorted({_cell(r) for r in sub}):
            for a, b in cfg["secondary_F"]:
                out["secondary"][f"{parent} | {cell} | {a} - {b} (F at k = {pk})"] = S2._strip(family_test(
                    sub, f_diff(a, b, cell=cell), sesoi=sesoi["M2"], cfg=pcfg, seed=S2._hseed(seed, parent, cell, a, b), sign=1))
        for a, b in cfg["secondary_M1"]:
            out["secondary"][f"{parent} | {a} - {b} (M1)"] = S2._strip(family_test(
                sub, m1_diff(a, b), sesoi=sesoi["M1"], cfg=pcfg, seed=S2._hseed(seed, parent, "M1", a, b), sign=1))
        per_k = {}
        for k in sorted({int(k) for r in sub for k in r["sets"]["IG"]}):
            per_k[str(k)] = {n: S2._pair_mean(sub, lambda r, n=n, k=k: S2._F_at(r, n, k) if r["full_gain"] >= floor else None)
                             for n in ["IG", *cfg["compare_selectors"]]}
        out["by_k"][parent] = per_k
    correct_family(out["family"], holm_alpha=float(cfg["holm_alpha"]), margin_alpha=float(cfg["margin_alpha"]),
                   tost_alpha=float(cfg["tost_alpha"]))
    return S2._strip(out)


def measure(ctx: RunContext, cfg: dict[str, Any], parents: list[dict[str, Any]], *, signal: str = "IG") -> dict[str, Any]:
    """One checkpoint: the gradient signal (the mean over ``ig_steps`` path midpoints) at every eligible cell of every parent, its
    sets over the k grid evaluated on the evaluation prompt. A set keeps the support-selected features before the evaluation
    pool filters them (``selected``) and after (``active``). Fails loudly above the declared share of parity exclusions."""
    handle = load_model(parents[0]["frozen_protocol"]["model"], device=ctx.device)
    n_steps, atp_tol = int(cfg["ig_steps"]), float(cfg["atp_parity_max_abs_m1"])
    compare = list(cfg["compare_selectors"])
    rows: dict[str, list[dict[str, Any]]] = {}
    raw: list[dict[str, Any]] = []
    cfgs, pks, provenance = {}, {}, {}
    atp_parity_max, seconds, backward = 0.0, 0.0, 0
    excluded: list[dict[str, Any]] = []
    attempted = 0
    for p in parents:
        pf, key, data, prov = p["frozen_protocol"], p["key"], p["data"], p["prov"]
        model_cfg = pf["model"]  # each parent's SAEs load with its own model config
        provenance[key] = {"run": p["run_dir"].as_posix(), "parent_protocol_hash": pf["protocol_hash"], **prov}
        pcfg = pf.get("config_resolved") or S2._resolve(pf["config"])
        cfgs[key], pks[key] = pcfg, int(pf["primary_k"])
        s0 = ctx.load_upstream(Path(pf["stage0_run"]) / "stage0_decisions.json")
        causal, grad_mode = s0.get("causal_mode", s0["precision_mode"]), s0.get("gradient_mode", s0["precision_mode"])
        checkpointed = s0.get("backward") == "checkpointed"
        strategy = {(True, True): "batched_suffix", (True, False): "batched", (False, True): "suffix", (False, False): "serial"}[
            (bool(s0["batching_allowed"]), bool(s0["suffix_caching_allowed"]))]
        batch_size = int(s0.get("batch_size", 8))
        ks = sorted(int(k) for k in pcfg["k_grid"])
        floor = pcfg["m2_min_full_gain"]
        trials: dict[str, S2.Trial] = {}
        for family in pf["relations"]:
            _, records = S2._load(Path(pcfg["data_dir"]), family, ctx.phase)
            for t in S2.build_trials(records, family):
                trials[t.key] = t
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
            ig_cache: dict[str, dict[int, float]] = {}

            def prompt(t):
                return Prompt(handle, sae, cache, t, layer, site, causal=causal, strategy=strategy, batch_size=batch_size)

            def ig_of(pr: Prompt) -> dict[int, float]:
                nonlocal backward
                if pr.t.key not in ig_cache:
                    g = path_gradient(handle, pr, layer, n_steps=n_steps, mode=grad_mode, checkpointed=checkpointed)
                    backward += n_steps
                    ig_cache[pr.t.key] = scores_from_gradient(pr, g)
                return ig_cache[pr.t.key]

            for r in sorted(todo, key=lambda x: x["trial"]):
                t0 = time.perf_counter()
                attempted += 1
                ev = prompt(trials[r["trial"]])
                effects = {int(f): v for f, v in r["effects"].items()}
                _, g0 = margin_gradient(handle, as_ids(ev.ids, handle.device), layer, ev.t.answers, readout=ev.readout, mode=grad_mode,
                                        checkpointed=checkpointed)
                backward += 1
                atp_m1 = S.ranking_metrics(scores_from_gradient(ev, g0[ev.positions]), effects, ks=[])["M1"]
                stored = r["metrics"]["ATP@in"]["M1"]
                diff = 0.0 if atp_m1 is None and stored is None else abs((atp_m1 or 0.0) - (stored or 0.0))
                atp_parity_max = max(atp_parity_max, diff)
                if diff > atp_tol:  # the integrated-gradients run's declared exclusion: listed, and the run fails if they exceed the declared share
                    excluded.append({"parent": key, "trial": r["trial"], "cell": cell, "recomputed": atp_m1, "stored": stored})
                    continue
                sup_rows = [at_cell[(r["pair"], r["direction"], tpl)] for tpl in r["support_templates"] if (r["pair"], r["direction"], tpl) in at_cell]
                sup = [prompt(trials[s["trial"]]) for s in sup_rows]
                ig_sup = S.support_scores(ig_of(x) for x in sup)
                ig_in = ig_of(ev)
                universe = sorted(set().union(*[set(x.pool) for x in sup])) if sup else []
                selected = {str(k): S.select_top(ig_sup, k, universe) for k in ks}
                sets = {k: ev.eff(v) for k, v in selected.items()}
                wanted = sorted({e for e in sets.values() if e})
                res = dict(zip(wanted, ev.evaluate(wanted)))
                m_clean, m_full = r["m"]["clean"], r["m"]["FULL"]
                entries = {}
                for k, e in sets.items():
                    margin = res[e].margin if e else m_clean
                    entries[k] = {"selected": selected[k], "active": list(e), "margin": margin, "F": S.recovery(margin, m_clean, m_full),
                                  "norms": [res[e].intended_norm, res[e].realized_norm] if e else [0.0, 0.0]}
                ig = {"sets": entries, "M1": S.ranking_metrics(ig_sup, effects, ks=[])["M1"], "M1_in": S.ranking_metrics(ig_in, effects, ks=[])["M1"]}
                dt = time.perf_counter() - t0
                seconds += dt
                raw.append({"parent": key, "trial": r["trial"], "relation": r["relation"], "pair": r["pair"], "template": r["template"],
                            "direction": r["direction"], "layer": layer, "site": site, "full_gain": r["full_gain"], signal.lower(): ig,
                            "atp_parity": diff, "seconds": dt})
                out.append(augmented(r, ig, compare, signal))
            del sae
            S2._free()
        rows[key] = out
    del handle
    S2._free()

    share = len(excluded) / attempted if attempted else 0.0
    if share > float(cfg["max_parity_exclusion_share"]):
        raise EngineeringFailed("parity", f"{len(excluded)} of {attempted} trials exceed the ATP parity bound ({share:.1%}; at most "
                                          f"{float(cfg['max_parity_exclusion_share']):.0%} may be excluded)", excluded[:20])
    return {"rows": rows, "raw": raw, "cfgs": cfgs, "pks": pks, "provenance": provenance, "atp_parity_max": atp_parity_max,
            "atp_tol": atp_tol, "excluded": excluded, "seconds": seconds, "backward": backward}


def run(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    if ctx.phase not in ("dev", "test"):
        raise RunContractError("integrated-gradients needs --phase dev or --phase test")
    if ctx.phase == "test" and json_hash(cfg) != json_hash(ctx.frozen["config"]):
        raise RunContractError("--config differs from the frozen protocol; a change needs an amendment")
    name, parents = _parents(ctx)
    if ctx.phase == "test" and ctx.frozen.get("parents") != {p["key"]: p["frozen_protocol"]["protocol_hash"] for p in parents}:
        raise RunContractError("the parents' protocols differ from the integrated-gradients run's frozen protocol")
    seed = int(cfg["seed"])
    m = measure(ctx, cfg, parents)
    rows, raw, cfgs, pks, provenance = m["rows"], m["raw"], m["cfgs"], m["pks"], m["provenance"]
    atp_parity_max, atp_tol, excluded, seconds, backward = m["atp_parity_max"], m["atp_tol"], m["excluded"], m["seconds"], m["backward"]
    write_results_zip(ctx.run.path, {"trials.jsonl": "".join(json.dumps(x, sort_keys=True, default=S2._jsonable) + "\n" for x in raw)})
    if ctx.phase == "dev":
        choices = {key: S2.toolkit_choices(sub, cfgs[key], cfg["toolkits"], pk=pks[key]) for key, sub in rows.items()}
    else:
        choices = ctx.frozen["toolkit_choices"]
    analysis = analyze(rows, cfgs, pks, cfg, choices=choices, seed=seed)
    report = json.loads(json.dumps({
        "phase": ctx.phase, "model": name, "parents": provenance, "n_trials": len(raw),
        "atp_parity_max": atp_parity_max, "atp_parity_tolerance": atp_tol, "parity_excluded": excluded, "toolkit_choices": choices,
        "timing": {"seconds": seconds, "backward_passes": backward, "seconds_per_trial": seconds / len(raw) if raw else None},
        "analysis": analysis}, default=S2._jsonable))
    summary = _summary(report)
    if ctx.phase == "dev":
        protocol = {"stage": "integrated-gradients", "smoke": ctx.smoke, "code_commit": ctx.git.get("commit"),
                    "source_run": ctx.run.path.as_posix(), "created_at": utc_now(), "config": cfg, "model": parents[0]["frozen_protocol"]["model"],
                    "parents": {k: v["parent_protocol_hash"] for k, v in provenance.items()}, "toolkit_choices": choices}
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
    lines = ["# Integrated gradients as a full selection signal", "",
             f"`{report['model']}`, phase {report['phase']}: {report['n_trials']} trial-cells over " + ", ".join(report["parents"]) + ". "
             f"ATP parity: worst M1 difference {report['atp_parity_max']:.2g} (tolerance {report['atp_parity_tolerance']:.2g}); "
             f"{len(report['parity_excluded'])} trials excluded beyond it. "
             f"Timing: {tm['seconds']:.0f} s, {tm['backward_passes']} backward passes" + (f", {spt:.1f} s per trial." if spt else "."), "",
             "## Family (Holm across the checkpoint's members; the decomposition analysis's margin tests beside it)", "",
             "| Contrast | Estimate [95%], label, Holm | Margin / TOST / reversed, Holm p |", "|---|---|---|"]
    for k, v in a["family"].items():
        mt = "n/a" if not v else f"{v['p_margin_holm']:.3g} / {v['p_tost_holm']:.3g} / {v['p_reversed_holm']:.3g}"
        lines.append(f"| {k} | {_ci(v)} | {mt} |")
    lines += ["", "## Secondary (unadjusted)", ""] + [f"- {k}: {_ci(v)}" for k, v in a["secondary"].items()]
    lines += ["", "## Recovered share per k (pair means, descriptive)", ""]
    for parent, per in a["by_k"].items():
        lines.append(f"- {parent}: " + "; ".join(f"k = {k}: " + ", ".join(f"{n} {v:.3f}" for n, v in vals.items() if v is not None)
                                                  for k, vals in per.items()))
    lines += ["", "## Next step", "", "Send back the files in the status line."]
    return "\n".join(lines) + "\n"
