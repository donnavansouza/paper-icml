"""Extended diagnostics:
  - ``python -m saeselect offtarget-gradients``: O1-O3 off-target collateral KL for MID and IG alongside NORM, JL-OUT, ATP, ORACLE.
  - ``python -m saeselect compositional-mechanism``: Compositional 1D path geometry (R7 IOI vs R8 Numerical Comparison),
    cos(grad_MID, grad_IG), and sparse-set 1D trajectories for MID, IG, ATP, JL-OUT.
"""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from saeselect import artifacts as A
from saeselect import stats
from saeselect.analysis import rebuild as R
from saeselect.hooks import EditSpec, ResidualEdits, ResidualRecorder
from saeselect.models import load_model, precision_mode
from saeselect.patching import as_ids, clean_run, margin_gradient
from saeselect.provenance import EngineeringFailed
from saeselect.readout import answer_margin, next_token_logprobs, off_target
from saeselect.results import write_results_zip
from saeselect.runner import Outcome, RunContext
from saeselect.stages import compositional as COMP
from saeselect.stages import mechanism as MECH
from saeselect.stages import selection as S2
from saeselect.stages.equal_size import _cell
from saeselect.stages.greedy_reference import choose_rows
from saeselect.stages.joint_selection import Prompt


def _forward_h_final(handle, ids: torch.Tensor, edits: list[EditSpec], readout: int, mode: str) -> torch.Tensor:
    last = handle.n_layers - 1
    with torch.no_grad(), precision_mode(handle, mode), ResidualRecorder(handle.layers, at=[last]) as rec, \
            ResidualEdits(handle.layers, edits):
        handle.forward(ids)
    return rec.activations[last][0, readout].float()


def _set_delta(ev: Prompt, feats: list[int], device: torch.device) -> torch.Tensor:
    active = [int(f) for f in feats if int(f) in ev.col]
    if not active:
        return torch.zeros_like(ev.full, dtype=torch.float32, device=device)
    cols = torch.as_tensor([ev.col[f] for f in active], dtype=torch.long, device=ev.da.device)
    da_s = ev.da.index_select(1, cols).float()
    W_s = ev.W.index_select(0, cols).float()
    return (da_s @ W_s).to(device)


def _pair_ci(rows: list[dict[str, Any]], fn, *, n_resamples: int, seed: int) -> dict[str, Any] | None:
    vals, _, strata = S2._cluster_means(rows, fn)
    if len(vals) < 2:
        return None
    res = stats.cluster_bootstrap(vals, n_resamples=n_resamples, seed=seed, strata=strata)
    return {"estimate": float(res.estimate), "ci95": [float(res.ci(0.95)[0]), float(res.ci(0.95)[1])], "n_pairs": len(vals)}


def _mid_concentration(alphas: list[float], derivs: list[float], lo: float = 0.375, hi: float = 0.625) -> float | None:
    a = np.asarray(alphas, dtype=float)
    d = np.abs(np.asarray(derivs, dtype=float))
    tot = float(d.sum())
    if tot <= 0.0:
        return None
    mask = (a >= lo - 1e-9) & (a <= hi + 1e-9)
    return float(d[mask].sum() / tot)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    na, nb = float(a.norm()), float(b.norm())
    if na <= 0.0 or nb <= 0.0:
        return None
    return float((a * b).sum() / (na * nb))


def _load_sae_from_s0(model_cfg: dict[str, Any], s0: dict[str, Any], layer: int, d_model: int, device: str):
    u = s0["sae"][str(layer)]
    return A.load_sae_for(
        model_cfg, layer=layer, width=u["width"], l0=u["l0"], d_model=d_model,
        suffix=u.get("suffix", ""), device=device, convention=u.get("convention"),
        repo_id=u.get("repo_id"), revision=u.get("revision"),
    )


# ===================================================================== Part A: Off-target O1-O3 for MID and IG

def _run_offtarget_target(ctx: RunContext, target: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    key = target["key"]
    pf = json.loads(Path(target["frozen"]).read_text(encoding="utf-8"))
    pcfg = pf.get("config_resolved") or S2._resolve(pf["config"])
    model_cfg = pf["model"]
    s0 = ctx.load_upstream(Path(pf["stage0_run"]) / "stage0_decisions.json")
    causal = s0.get("causal_mode", s0["precision_mode"])
    strategy = {(True, True): "batched_suffix", (True, False): "batched", (False, True): "suffix", (False, False): "serial"}[
        (bool(s0["batching_allowed"]), bool(s0["suffix_caching_allowed"]))]
    batch_size = int(s0.get("batch_size", 8))
    pk = int(pf["primary_k"])
    floor = float(pcfg["m2_min_full_gain"])
    tol = float(pcfg["parity_probe"]["max_abs_margin_diff"])
    selectors = list(cfg["offtarget_selectors"])
    n_pairs = int(cfg["n_pairs"]) if ctx.limit is None else ctx.limit

    data = R.read_run(Path(target["parent"]))
    ig_sets = MECH._load_ext_sets(Path(target["ig_zip"]), key, "ig", pk)
    mid_sets = MECH._load_ext_sets(Path(target["mid_zip"]), key, "mid", pk)
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for r in data["rows"]:
        if r["full_gain"] >= floor:
            by_cell.setdefault(_cell(r), []).append(r)
    cells = sorted(by_cell)
    ref_rows = choose_rows(by_cell[cells[0]], cell=cells[0], n_pairs=n_pairs, seed=int(cfg["seed"]))
    chosen_keys = {(r["pair"], r["template"], r["direction"]) for r in ref_rows}

    trial_by_key: dict[str, S2.Trial] = {}
    for family in pf["relations"]:
        _, records = S2._load(Path(pcfg["data_dir"]), family, "test")
        for t in S2.build_trials(records, family):
            trial_by_key[t.key] = t

    handle = load_model(model_cfg, device=ctx.device)
    t0 = time.perf_counter()
    out_rows: list[dict[str, Any]] = []
    worst_parity = 0.0

    for cell in cells:
        layer, site = int(cell.split("/")[0]), cell.split("/")[1]
        cache = S2.PromptCache(handle, [layer], causal)
        sae = _load_sae_from_s0(model_cfg, s0, layer, handle.d_model, ctx.device)
        cell_rows = [r for r in by_cell[cell] if (r["pair"], r["template"], r["direction"]) in chosen_keys]
        for r in cell_rows:
            t = trial_by_key[r["trial"]]
            ev = Prompt(handle, sae, cache, t, layer, site, causal=causal, strategy=strategy, batch_size=batch_size)
            ids = as_ids(ev.ids, handle.device)
            ro = ev.readout
            pos = ev.positions
            dh_full = ev.full.float()

            h_clean = _forward_h_final(handle, ids, [], ro, causal)
            h_full = _forward_h_final(handle, ids, [EditSpec(layer=layer, positions=pos, delta=dh_full)], ro, causal)
            lp_clean = next_token_logprobs(h_clean, handle.head)
            lp_full = next_token_logprobs(h_full, handle.head)
            m_clean = float(answer_margin(h_clean, handle.head, t.answers))
            m_full = float(answer_margin(h_full, handle.head, t.answers))
            full_gain = m_full - m_clean
            full_norm = float(dh_full.norm())
            if full_gain < floor:
                continue

            row_sigs: dict[str, Any] = {}
            for sig in selectors:
                if sig == "IG":
                    entry = ig_sets.get((r["trial"], cell))
                elif sig == "MID":
                    entry = mid_sets.get((r["trial"], cell))
                else:
                    entry = (r["sets"].get(sig) or {}).get(str(pk))
                if entry is None:
                    continue
                feats = [int(f) for f in entry.get("active", entry.get("selected", []))]
                delta = _set_delta(ev, feats, dh_full.device)
                h_ed = _forward_h_final(handle, ids, [EditSpec(layer=layer, positions=pos, delta=delta)], ro, causal)
                lp_ed = next_token_logprobs(h_ed, handle.head)
                m_ed = float(answer_margin(h_ed, handle.head, t.answers))
                f_val = (m_ed - m_clean) / full_gain
                if entry.get("F") is not None:
                    worst_parity = max(worst_parity, abs(f_val - float(entry["F"])))
                ot = off_target(lp_ed, lp_clean, lp_full, t.answers.ids)
                rho = float(delta.norm() / full_norm) if full_norm > 0 else 0.0
                row_sigs[sig] = {"F": f_val, "rho": rho, "O1": ot["O1"], "O2": ot["O2"], "O3": ot["O3"]}

            out_rows.append({
                "key": key, "trial": r["trial"], "relation": r["relation"], "pair": r["pair"],
                "layer": layer, "site": site, "full_gain": full_gain, "signals": row_sigs,
            })
        del sae, cache
        S2._free()

    del handle
    S2._free()
    if worst_parity > max(tol, 0.02):
        raise EngineeringFailed("parity", f"{key}: worst F parity {worst_parity:.4e}")

    n_res = int(cfg["bootstrap_resamples"])
    seed = int(cfg["seed"])
    means = {}
    for sig in selectors:
        sub = [r for r in out_rows if sig in r["signals"]]
        means[sig] = {
            m: _pair_ci(sub, lambda r, s=sig, m=m: r["signals"][s][m], n_resamples=n_res, seed=S2._hseed(seed, key, sig, m))
            for m in ("F", "rho", "O1", "O2", "O3")
        }
        f_est = means[sig]["F"]["estimate"] if means[sig]["F"] else None
        o1_est = means[sig]["O1"]["estimate"] if means[sig]["O1"] else None
        means[sig]["O1_per_F"] = (o1_est / f_est) if (f_est and o1_est is not None) else None

    contrasts = {}
    for a, b in (("MID", "NORM"), ("MID", "ATP"), ("MID", "JL-OUT"), ("IG", "NORM"), ("IG", "MID")):
        sub = [r for r in out_rows if a in r["signals"] and b in r["signals"]]
        contrasts[f"{a} - {b} (O1)"] = _pair_ci(
            sub, lambda r, a=a, b=b: r["signals"][a]["O1"] - r["signals"][b]["O1"],
            n_resamples=n_res, seed=S2._hseed(seed, key, "O1", a, b),
        )
        contrasts[f"{a} - {b} (F)"] = _pair_ci(
            sub, lambda r, a=a, b=b: r["signals"][a]["F"] - r["signals"][b]["F"],
            n_resamples=n_res, seed=S2._hseed(seed, key, "F", a, b),
        )

    return {
        "key": key, "primary_k": pk, "n_trials": len(out_rows), "worst_F_parity": worst_parity,
        "seconds": time.perf_counter() - t0, "means": means, "contrasts": contrasts, "rows": out_rows,
    }


def run_offtarget(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    summaries: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for target in cfg["offtarget_targets"]:
        res = _run_offtarget_target(ctx, target, cfg)
        all_rows.extend(res.pop("rows"))
        summaries[target["key"]] = res

    write_results_zip(ctx.run.path, {"trials.jsonl": "".join(json.dumps(x, sort_keys=True) + "\n" for x in all_rows)})
    lines = ["# Off-target collateral KL (`O1`–`O3`) for `MID` and `IG`", ""]
    for key, s in summaries.items():
        lines += [
            f"## `{key}` (k = {s['primary_k']}, {s['n_trials']} trial-cells, worst F parity {s['worst_F_parity']:.2e}, {s['seconds']:.0f}s)", "",
            "| Signal | F | rho | O1 (nats) | O2 | O3 | O1 / F |", "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for sig, m in s["means"].items():
            if not m["F"]:
                continue
            lines.append(
                f"| {sig} | {m['F']['estimate']:.3f} | {m['rho']['estimate']:.3f} | {m['O1']['estimate']:.2f} "
                f"| {m['O2']['estimate']:.3f} | {m['O3']['estimate']:.2f} | {m['O1_per_F']:.2f} |"
            )
        lines += ["", "| Contrast | Estimate [95%] |", "|---|---|"]
        for cname, cv in s["contrasts"].items():
            if cv:
                lines.append(f"| {cname} | {cv['estimate']:+.3f} [{cv['ci95'][0]:+.3f}, {cv['ci95'][1]:+.3f}] |")
        lines.append("")
    report = {"part": "offtarget_gradients", "summaries": summaries}
    return Outcome(status="PASS", summary="\n".join(lines), report=report, send_back=["results.zip"])


# ===================================================================== Part B: Compositional path geometry + sparse trajectories

def _run_comp_mech_target(ctx: RunContext, target: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    key, rel, cell = target["key"], target["relation"], target["cell"]
    layer, site = int(cell.split("/")[0]), cell.split("/")[1]
    pf = json.loads(Path(target["comp_frozen"]).read_text(encoding="utf-8"))
    comp_cfg = pf["config"]
    model_cfg = pf["model"]
    s0 = ctx.load_upstream(Path(comp_cfg["stage0_runs"][model_cfg["name"]]) / "stage0_decisions.json")
    causal = s0.get("causal_mode", s0["precision_mode"])
    grad_mode = s0.get("gradient_mode", s0["precision_mode"])
    checkpointed = s0.get("backward") == "checkpointed"
    strategy = {(True, True): "batched_suffix", (True, False): "batched", (False, True): "suffix", (False, False): "serial"}[
        (bool(s0["batching_allowed"]), bool(s0["suffix_caching_allowed"]))]
    batch_size = int(s0.get("batch_size", 8))
    pk = int(pf["primary_k"])
    floor = float(comp_cfg["m2_min_full_gain"])
    n_steps = int(cfg["n_steps"])
    set_alphas = [float(a) for a in cfg["set_alphas"]]
    selectors = list(cfg["comp_selectors"])
    n_pairs = int(cfg["n_pairs"]) if ctx.limit is None else ctx.limit

    with zipfile.ZipFile(Path(target["comp_test"]) / "results.zip") as z:
        stored_rows = [json.loads(line) for line in io.TextIOWrapper(z.open("trials.jsonl"), encoding="utf-8")]
    sub_rows = [r for r in stored_rows if r["relation"] == rel and _cell(r) == cell and r["full_gain"] >= floor]
    chosen = choose_rows(sub_rows, cell=cell, n_pairs=n_pairs, seed=int(cfg["seed"]))

    handle = load_model(model_cfg, device=ctx.device)
    all_trials = COMP.build_compositional_trials(handle.tokenizer, comp_cfg, phase="test")
    trial_by_key = {t.key: t for t in all_trials[rel]}
    sae = _load_sae_from_s0(model_cfg, s0, layer, handle.d_model, ctx.device)

    alphas = [i / n_steps for i in range(n_steps + 1)]
    ig_mids = [(i + 0.5) / n_steps for i in range(n_steps)]
    t0 = time.perf_counter()
    trial_recs: list[dict[str, Any]] = []

    for r in chosen:
        t = trial_by_key[r["trial"]]
        pos = t.concept_positions if site == "concept" else [t.readout_position]
        a_src, hf_src = clean_run(handle, as_ids(t.src_ids, handle.device), [layer], mode=causal)
        a_don, _ = clean_run(handle, as_ids(t.don_ids, handle.device), [layer], mode=causal)
        ev = COMP._PromptView(
            handle, sae, t, layer, site,
            a_src[layer][pos], a_don[layer][pos], hf_src[t.readout_position],
            causal=causal, strategy=strategy, batch_size=batch_size,
        )
        ids = as_ids(ev.ids, handle.device)
        ro = ev.readout
        dh_full = ev.full.float()

        margins, derivs = [], []
        g_mid, g_src = None, None
        for alpha in alphas:
            edit = None if alpha == 0.0 else EditSpec(layer=layer, positions=pos, delta=(alpha * dh_full))
            m_a, g_all = margin_gradient(
                handle, ids, layer, t.answers, readout=ro,
                mode=grad_mode, checkpointed=checkpointed, edit=edit,
            )
            g_pos = g_all[pos].float()
            margins.append(float(m_a))
            derivs.append(float((g_pos * dh_full).sum().item()))
            if alpha == 0.0:
                g_src = g_pos.detach().cpu()
            if abs(alpha - 0.5) < 1e-9:
                g_mid = g_pos.detach().cpu()

        full_gain = margins[-1] - margins[0]
        if full_gain < floor:
            continue
        f_curve = [(m - margins[0]) / full_gain for m in margins]
        d_norm = [d / full_gain for d in derivs]
        alpha_zero = MECH._zero_crossing(alphas, margins)
        alpha_peak = alphas[int(np.argmax(d_norm))]
        mid_conc = _mid_concentration(alphas, d_norm)

        g_ig = torch.zeros_like(dh_full, dtype=torch.float32, device="cpu")
        for alpha in ig_mids:
            _, g_all = margin_gradient(
                handle, ids, layer, t.answers, readout=ro,
                mode=grad_mode, checkpointed=checkpointed,
                edit=EditSpec(layer=layer, positions=pos, delta=(alpha * dh_full)),
            )
            g_ig += g_all[pos].float().detach().cpu() / len(ig_mids)
        cos_mid_ig = _cosine(g_mid, g_ig) if g_mid is not None else None
        cos_src_ig = _cosine(g_src, g_ig) if g_src is not None else None

        set_trajs: dict[str, Any] = {}
        for sig in selectors:
            entry = (r["sets"].get(sig) or {}).get(str(pk))
            if entry is None:
                continue
            feats = [int(f) for f in entry.get("active", entry.get("selected", []))]
            delta_s = _set_delta(ev, feats, dh_full.device)
            s_margins = []
            for sa in set_alphas:
                if sa == 0.0:
                    s_margins.append(margins[0])
                else:
                    h_ed = _forward_h_final(handle, ids, [EditSpec(layer=layer, positions=pos, delta=sa * delta_s)], ro, causal)
                    s_margins.append(float(answer_margin(h_ed, handle.head, t.answers)))
            s_f = [(m - margins[0]) / full_gain for m in s_margins]
            set_trajs[sig] = {
                "F_curve": s_f,
                "F_end": s_f[-1],
                "alpha_zero": MECH._zero_crossing(set_alphas, s_margins),
                "crossed_zero": MECH._zero_crossing(set_alphas, s_margins) is not None,
            }

        trial_recs.append({
            "key": key, "trial": r["trial"], "pair": r["pair"], "relation": rel, "cell": cell,
            "full_gain": full_gain, "F_curve": f_curve, "d_norm": d_norm,
            "alpha_zero": alpha_zero, "alpha_peak": alpha_peak, "mid_conc": mid_conc,
            "cos_mid_ig": cos_mid_ig, "cos_src_ig": cos_src_ig, "set_trajs": set_trajs,
        })

    del sae, handle
    S2._free()

    az = [x["alpha_zero"] for x in trial_recs if x["alpha_zero"] is not None]
    ap = [x["alpha_peak"] for x in trial_recs]
    mc = [x["mid_conc"] for x in trial_recs if x["mid_conc"] is not None]
    c_mi = [x["cos_mid_ig"] for x in trial_recs if x["cos_mid_ig"] is not None]
    c_si = [x["cos_src_ig"] for x in trial_recs if x["cos_src_ig"] is not None]
    set_sum = {}
    for sig in selectors:
        sub_t = [x for x in trial_recs if sig in x["set_trajs"]]
        c_rate = float(np.mean([x["set_trajs"][sig]["crossed_zero"] for x in sub_t])) if sub_t else 0.0
        s_az = [x["set_trajs"][sig]["alpha_zero"] for x in sub_t if x["set_trajs"][sig]["alpha_zero"] is not None]
        f_end = float(np.mean([x["set_trajs"][sig]["F_end"] for x in sub_t])) if sub_t else 0.0
        set_sum[sig] = {
            "mean_F": f_end,
            "cross_share": c_rate,
            "median_alpha_zero": float(np.median(s_az)) if s_az else None,
        }

    return {
        "key": key, "relation": rel, "cell": cell, "primary_k": pk, "n_trials": len(trial_recs),
        "seconds": time.perf_counter() - t0,
        "alphas": alphas,
        "mean_F": np.mean([x["F_curve"] for x in trial_recs], axis=0).tolist() if trial_recs else [],
        "mean_d_norm": np.mean([x["d_norm"] for x in trial_recs], axis=0).tolist() if trial_recs else [],
        "cross_share": len(az) / len(trial_recs) if trial_recs else 0.0,
        "median_alpha_zero": float(np.median(az)) if az else None,
        "iqr_alpha_zero": float(np.percentile(az, 75) - np.percentile(az, 25)) if az else None,
        "median_alpha_peak": float(np.median(ap)) if ap else None,
        "iqr_alpha_peak": float(np.percentile(ap, 75) - np.percentile(ap, 25)) if ap else None,
        "mean_mid_conc": float(np.mean(mc)) if mc else None,
        "median_cos_mid_ig": float(np.median(c_mi)) if c_mi else None,
        "median_cos_src_ig": float(np.median(c_si)) if c_si else None,
        "set_trajs": set_sum,
        "rows": trial_recs,
    }


def run_comp_mech(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    summaries: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for target in cfg["comp_targets"]:
        res = _run_comp_mech_target(ctx, target, cfg)
        all_rows.extend(res.pop("rows"))
        summaries[target["key"]] = res

    write_results_zip(ctx.run.path, {"trials.jsonl": "".join(json.dumps(x, sort_keys=True) + "\n" for x in all_rows)})
    lines = [
        "# Compositional Path Geometry & Sparse-Set Trajectories", "",
        "| Target | Cell | n | med alpha_0 (IQR) | med alpha_peak (IQR) | mid conc. | med cos(g_MID, g_IG) | med cos(g_SRC, g_IG) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, s in summaries.items():
        az = f"{s['median_alpha_zero']:.3f} ({s['iqr_alpha_zero']:.3f})" if s["median_alpha_zero"] is not None else "n/a"
        ap = f"{s['median_alpha_peak']:.3f} ({s['iqr_alpha_peak']:.3f})" if s["median_alpha_peak"] is not None else "n/a"
        mc = f"{s['mean_mid_conc']:.3f}" if s["mean_mid_conc"] is not None else "n/a"
        cmi = f"{s['median_cos_mid_ig']:.3f}" if s["median_cos_mid_ig"] is not None else "n/a"
        csi = f"{s['median_cos_src_ig']:.3f}" if s["median_cos_src_ig"] is not None else "n/a"
        lines.append(f"| {key} | {s['cell']} | {s['n_trials']} | {az} | {ap} | {mc} | {cmi} | {csi} |")
    lines += ["", "## Sparse-set trajectories (mean F / share crossing zero / median alpha_0)", ""]
    for key, s in summaries.items():
        parts = []
        for sig, sv in s["set_trajs"].items():
            saz = f"{sv['median_alpha_zero']:.2f}" if sv["median_alpha_zero"] is not None else "n/a"
            parts.append(f"{sig}: F={sv['mean_F']:.3f}, cross={sv['cross_share']:.0%}, a0={saz}")
        lines.append(f"- **{key}:** " + "; ".join(parts))
    report = {"part": "compositional_mechanism", "summaries": summaries}
    return Outcome(status="PASS", summary="\n".join(lines), report=report, send_back=["results.zip"])
