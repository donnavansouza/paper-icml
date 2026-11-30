"""``python -m saeselect mechanism``: path-mechanism, unified diagnostic for the gradient-location hump and non-additive remainder (README.md).

    python -m saeselect mechanism --config configs/extensions/mechanism.yaml --out runs/mechanism --device cuda

Descriptive diagnostic on the 40-pair seeded subset at the three shallowest factual concept cells (Gemma-IT 12/concept,
Gemma base 12/concept, Llama 8/concept). Measures:
  1. The 1D full-patch path profile m(alpha), F(alpha), ||grad m(alpha)||, and grad m(alpha) . Delta h_FULL for alpha in [0, 1].
  2. For each of 7 selectors (NORM, LL-OUT, JL-OUT, ATP, MID, IG, ORACLE), its exact F_k, U_k, N_k, its own 1D path curve
     F_S(alpha), its geometric alignment with Delta h_FULL (rho, cos, proj_full, orth_norm_ratio), its feature-feature
     coherence, its directional derivatives along grad m(0), grad m(0.5) and grad_IG, and its 1D S-curve prediction
     F_FULL(proj_full).
  3. Explanatory power (Spearman and R^2) predicting F_k and N_k across trials x selectors and within trials.
"""

from __future__ import annotations

import io
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from saeselect import artifacts as A
from saeselect import signals as S
from saeselect.analysis import rebuild as R
from saeselect.hooks import EditSpec
from saeselect.models import load_model
from saeselect.patching import as_ids, margin_gradient
from saeselect.provenance import EngineeringFailed, sha256_file
from saeselect.results import write_results_zip
from saeselect.runner import Outcome, RunContext
from saeselect.stages import selection as S2
from saeselect.stages.equal_size import _cell
from saeselect.stages.greedy_reference import choose_rows
from saeselect.stages.joint_selection import Prompt


def _load_ext_sets(zip_path: Path, parent_key: str, field: str, pk: int) -> dict[tuple[str, str], dict[str, Any]]:
    with zipfile.ZipFile(zip_path) as z:
        rows = [json.loads(line) for line in io.TextIOWrapper(z.open("trials.jsonl"), encoding="utf-8")]
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        if r.get("parent") != parent_key:
            continue
        entry = (r.get(field) or {}).get("sets", {}).get(str(pk))
        if entry is not None:
            out[(r["trial"], _cell(r))] = entry
    return out


def _interp_1d(alphas: list[float], vals: list[float], x: float) -> float:
    """Linearly interpolates vals(alphas) at x, clamped to [alphas[0], alphas[-1]]."""
    if x <= alphas[0]:
        return float(vals[0])
    if x >= alphas[-1]:
        return float(vals[-1])
    return float(np.interp(x, alphas, vals))


def _zero_crossing(alphas: list[float], margins: list[float]) -> float | None:
    """First alpha in [0, 1] where margin crosses from <= 0 to >= 0 (linear interpolation)."""
    for i in range(len(alphas) - 1):
        m0, m1 = margins[i], margins[i + 1]
        if m0 <= 0.0 <= m1 and m1 > m0:
            frac = -m0 / (m1 - m0)
            return float(alphas[i] + frac * (alphas[i + 1] - alphas[i]))
    return None


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    ax, ay = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if np.std(ax) == 0.0 or np.std(ay) == 0.0:
        return None
    rx = np.argsort(np.argsort(ax)).astype(float)
    ry = np.argsort(np.argsort(ay)).astype(float)
    # Tie-aware average ranks via scipy-free fallback or saeselect.stats
    from saeselect import stats
    return float(stats.spearman(ax, ay))


def _r2_linear(x: list[float], y: list[float]) -> float | None:
    """R^2 of an ordinary least-squares fit y ~ a + b*x."""
    if len(x) < 3:
        return None
    ax, ay = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    vx, vy = float(np.var(ax)), float(np.var(ay))
    if vx == 0.0 or vy == 0.0:
        return None
    corr = float(np.corrcoef(ax, ay)[0, 1])
    return corr * corr


def _r2_identity(pred: list[float], y: list[float]) -> float | None:
    """Unfitted R^2 = 1 - SS_res / SS_tot for a zero-parameter prediction."""
    if len(pred) < 2:
        return None
    ap, ay = np.asarray(pred, dtype=float), np.asarray(y, dtype=float)
    sst = float(np.sum((ay - np.mean(ay)) ** 2))
    if sst == 0.0:
        return None
    ssr = float(np.sum((ay - ap) ** 2))
    return float(1.0 - ssr / sst)


def _measure_target(ctx: RunContext, target: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    key, cell = target["key"], target["cell"]
    pf = json.loads(Path(target["frozen"]).read_text(encoding="utf-8"))
    pcfg = pf.get("config_resolved") or S2._resolve(pf["config"])
    model_cfg = pf["model"]
    s0 = ctx.load_upstream(Path(pf["stage0_run"]) / "stage0_decisions.json")
    causal = s0.get("causal_mode", s0["precision_mode"])
    grad_mode = s0.get("gradient_mode", s0["precision_mode"])
    checkpointed = s0.get("backward") == "checkpointed"
    strategy = {(True, True): "batched_suffix", (True, False): "batched", (False, True): "suffix", (False, False): "serial"}[
        (bool(s0["batching_allowed"]), bool(s0["suffix_caching_allowed"]))]
    batch_size = int(s0.get("batch_size", 8))
    pk = int(pf["primary_k"])
    floor = float(pcfg["m2_min_full_gain"])
    tol = float(pcfg["parity_probe"]["max_abs_margin_diff"])
    n_steps = int(cfg["n_steps"])
    set_alphas = [float(a) for a in cfg["set_alphas"]]
    selectors = list(cfg["selectors"])
    n_pairs = int(cfg["n_pairs"]) if ctx.limit is None else ctx.limit

    parent_data = R.read_run(Path(target["test_run"]))
    eligible_rows = [r for r in parent_data["rows"] if _cell(r) == cell and r["full_gain"] >= floor]
    selected_rows = choose_rows(eligible_rows, cell=cell, n_pairs=n_pairs, seed=int(cfg["subset_seed"]))

    ig_sets = _load_ext_sets(Path(target["ig_run"]), key, "ig", pk) if target.get("ig_run") else {}
    mid_sets = _load_ext_sets(Path(target["mid_run"]), key, "mid", pk) if target.get("mid_run") else {}

    trials: dict[str, S2.Trial] = {}
    for family in pf["relations"]:
        _, records = S2._load(Path(pcfg["data_dir"]), family, "test")
        for t in S2.build_trials(records, family):
            trials[t.key] = t

    layer, site = int(cell.split("/")[0]), cell.split("/")[1]
    handle = load_model(model_cfg, device=ctx.device)
    cache = S2.PromptCache(handle, [layer], causal)
    u = s0["sae"][str(layer)]
    sae = A.load_sae_for(model_cfg, layer=layer, width=u["width"], l0=u["l0"], d_model=handle.d_model, suffix=u.get("suffix", ""),
                         device=ctx.device, convention=u.get("convention"), repo_id=u.get("repo_id"), revision=u.get("revision"))

    alphas = [j / n_steps for j in range(n_steps + 1)]
    out_rows: list[dict[str, Any]] = []
    parity_max = 0.0
    t_start = time.perf_counter()

    for r in sorted(selected_rows, key=lambda x: x["trial"]):
        t = trials[r["trial"]]
        ev = Prompt(handle, sae, cache, t, layer, site, causal=causal, strategy=strategy, batch_size=batch_size)
        m_clean, m_full = float(r["m"]["clean"]), float(r["m"]["FULL"])
        full_gain = m_full - m_clean
        dh_full = ev.full.float()  # [|P|, d]
        full_norm_sq = float((dh_full * dh_full).sum().item())
        full_norm = math.sqrt(max(full_norm_sq, 1e-30))

        # 1. Full-patch 1D path profile (margin + gradient at 17 points alpha = 0..1)
        m_path: list[float] = []
        f_path: list[float] = []
        gnorm_path: list[float] = []
        dderiv_path: list[float] = []
        g_src = None
        g_mid = None
        g_sum = torch.zeros_like(dh_full)
        ids_dev = as_ids(ev.ids, handle.device)
        for j, a in enumerate(alphas):
            edit = None if a == 0.0 else EditSpec(layer=layer, positions=ev.positions, delta=(a * dh_full))
            m_a, g_all = margin_gradient(handle, ids_dev, layer, ev.t.answers, readout=ev.readout,
                                         mode=grad_mode, checkpointed=checkpointed, edit=edit)
            g_pos = g_all[ev.positions].float()
            # Measure exact causal margin at alpha in causal precision for clean F(alpha)
            if a == 0.0:
                m_exact = m_clean
                g_src = g_pos.clone()
            elif a == 1.0:
                m_exact = m_full
            else:
                m_exact = ev.ev.evaluate([[edit]])[0].margin
            if abs(a - 0.5) < 1e-9:
                g_mid = g_pos.clone()
            if j > 0:
                # Trapezoidal / midpoint average of interior gradients
                g_sum = g_sum + g_pos
            m_path.append(float(m_exact))
            f_path.append(float(S.recovery(m_exact, m_clean, m_full)))
            gnorm_path.append(float(g_pos.norm().item()))
            dderiv_path.append(float((g_pos * dh_full).sum().item()))
        g_avg = g_sum / n_steps

        alpha_zero = _zero_crossing(alphas, m_path)
        peak_idx = int(np.argmax(dderiv_path))
        alpha_peak = float(alphas[peak_idx])
        s_curve_ratio = float(dderiv_path[peak_idx] / max(abs(dderiv_path[0]), 1e-6))

        # 2. Per-selector geometric, path, and remainder profile
        effects = {int(f): float(v) for f, v in r["effects"].items()}
        sel_out: dict[str, Any] = {}
        # Build all set deltas & batch-evaluate set_alphas in one go per trial
        set_deltas: dict[str, torch.Tensor] = {}
        set_meta: dict[str, dict[str, Any]] = {}
        specs_to_eval: list[list[EditSpec]] = []
        eval_keys: list[tuple[str, float]] = []

        for sel in selectors:
            if sel == "IG":
                entry = ig_sets.get((r["trial"], cell))
            elif sel == "MID":
                entry = mid_sets.get((r["trial"], cell))
            else:
                entry = (r["sets"].get(sel) or {}).get(str(pk))
            if entry is None:
                continue
            active = [int(f) for f in entry["active"] if int(f) in ev.col]
            if not active:
                continue
            cols = torch.as_tensor([ev.col[f] for f in active], dtype=torch.long, device=ev.da.device)
            da_s = ev.da.index_select(1, cols).float()  # [|P|, m]
            W_s = ev.W.index_select(0, cols).float()    # [m, d]
            delta = (da_s @ W_s).to(dh_full.device)     # [|P|, d]
            set_deltas[sel] = delta
            # Feature-feature coherence: ||sum_i v_i||^2 / sum_i ||v_i||^2
            # For each feature i, v_i has shape [|P|, d], so ||v_i||^2 = (sum_p da_s[p,i]^2) * ||W_s[i]||^2
            indiv_sq = float(((da_s * da_s).sum(dim=0) * (W_s * W_s).sum(dim=1)).sum().item())
            delta_sq = float((delta * delta).sum().item())
            delta_norm = math.sqrt(max(delta_sq, 1e-30))
            coherence = float(delta_sq / indiv_sq) if indiv_sq > 1e-30 else 1.0
            dot_full = float((delta * dh_full).sum().item())
            cos_full = float(dot_full / (delta_norm * full_norm))
            proj_full = float(dot_full / full_norm_sq)
            orth = delta - proj_full * dh_full
            orth_norm_ratio = float(orth.norm().item() / full_norm)
            u_val = float(sum(effects.get(f, 0.0) for f in active) / full_gain)
            set_meta[sel] = {
                "n_active": len(active),
                "stored_F": float(entry["F"]),
                "stored_margin": float(entry["margin"]),
                "U": u_val,
                "rho": float(delta_norm / full_norm),
                "cos_full": cos_full,
                "proj_full": proj_full,
                "orth_norm_ratio": orth_norm_ratio,
                "coherence": coherence,
                "dot_grad_src": float((g_src * delta).sum().item() / full_gain),
                "dot_grad_mid": float((g_mid * delta).sum().item() / full_gain),
                "dot_grad_ig": float((g_avg * delta).sum().item() / full_gain),
                "f_pred_scurve": _interp_1d(alphas, f_path, proj_full),
            }
            for a in set_alphas:
                specs_to_eval.append([EditSpec(layer=layer, positions=ev.positions, delta=(a * delta))])
                eval_keys.append((sel, a))

        eval_res = ev.ev.evaluate(specs_to_eval) if specs_to_eval else []
        by_sel_alpha: dict[tuple[str, float], float] = {k: float(res.margin) for k, res in zip(eval_keys, eval_res)}

        for sel, meta in set_meta.items():
            f_curve = {f"{a:.2f}": float(S.recovery(by_sel_alpha[(sel, a)], m_clean, m_full)) for a in set_alphas}
            m_1 = by_sel_alpha[(sel, 1.0)]
            diff = abs(m_1 - meta["stored_margin"])
            parity_max = max(parity_max, diff)
            if diff > tol:
                raise EngineeringFailed("parity", f"{key} {r['trial']} {sel}: recomputed margin {m_1:.6g}, stored {meta['stored_margin']:.6g} (tol {tol})")
            f_val = f_curve["1.00"]
            n_val = f_val - meta["U"]
            f_half = f_curve.get("0.50")
            superlin = float(f_val / (2.0 * f_half)) if f_half is not None and abs(f_half) > 1e-4 else None
            sel_out[sel] = {
                **meta,
                "F": f_val,
                "N": n_val,
                "n_pred_scurve": meta["f_pred_scurve"] - meta["U"],
                "F_curve": f_curve,
                "superlinear_ratio": superlin,
            }

        out_rows.append({
            "parent": key, "trial": r["trial"], "relation": r["relation"], "pair": r["pair"], "template": r["template"],
            "direction": r["direction"], "cell": cell, "full_gain": full_gain, "m_clean": m_clean, "m_full": m_full,
            "path": {
                "alphas": alphas, "m": m_path, "F": f_path, "grad_norm": gnorm_path, "dir_deriv": dderiv_path,
                "alpha_zero": alpha_zero, "alpha_peak_deriv": alpha_peak, "s_curve_ratio": s_curve_ratio,
            },
            "selectors": sel_out,
        })

    del sae, cache, handle
    S2._free()
    elapsed = time.perf_counter() - t_start
    return {"key": key, "cell": cell, "n_trials": len(out_rows), "n_pairs": len({x["pair"] for x in out_rows}),
            "parity_max": parity_max, "seconds": elapsed, "rows": out_rows}


def summarize_target(rows: list[dict[str, Any]], selectors: list[str]) -> dict[str, Any]:
    """Aggregates path curves, per-selector geometry, and explanatory power for F and N."""
    if not rows:
        return {}
    alphas = rows[0]["path"]["alphas"]
    mean_F = [float(np.mean([r["path"]["F"][j] for r in rows])) for j in range(len(alphas))]
    mean_m = [float(np.mean([r["path"]["m"][j] for r in rows])) for j in range(len(alphas))]
    mean_gnorm = [float(np.mean([r["path"]["grad_norm"][j] for r in rows])) for j in range(len(alphas))]
    mean_dderiv = [float(np.mean([r["path"]["dir_deriv"][j] for r in rows])) for j in range(len(alphas))]
    mean_dderiv_norm = [float(np.mean([r["path"]["dir_deriv"][j] / r["full_gain"] for r in rows])) for j in range(len(alphas))]
    az = [r["path"]["alpha_zero"] for r in rows if r["path"]["alpha_zero"] is not None]
    ap = [r["path"]["alpha_peak_deriv"] for r in rows]
    sr = [r["path"]["s_curve_ratio"] for r in rows]

    per_sel: dict[str, Any] = {}
    for sel in selectors:
        vals = [r["selectors"][sel] for r in rows if sel in r["selectors"]]
        if not vals:
            continue
        fields = ("F", "U", "N", "rho", "cos_full", "proj_full", "orth_norm_ratio", "coherence",
                  "dot_grad_src", "dot_grad_mid", "dot_grad_ig", "f_pred_scurve", "n_pred_scurve")
        entry = {f: float(np.mean([v[f] for v in vals])) for f in fields}
        entry["F_curve"] = {k: float(np.mean([v["F_curve"][k] for v in vals])) for k in vals[0]["F_curve"]}
        entry["n_trials"] = len(vals)
        per_sel[sel] = entry

    # Pooled explanatory power across all (trial, selector) observations
    obs = [v for r in rows for v in r["selectors"].values()]
    y_F = [v["F"] for v in obs]
    y_N = [v["N"] for v in obs]
    predictors = {
        "rho": [v["rho"] for v in obs],
        "cos_full": [v["cos_full"] for v in obs],
        "proj_full": [v["proj_full"] for v in obs],
        "coherence": [v["coherence"] for v in obs],
        "dot_grad_src": [v["dot_grad_src"] for v in obs],
        "dot_grad_mid": [v["dot_grad_mid"] for v in obs],
        "dot_grad_ig": [v["dot_grad_ig"] for v in obs],
        "f_pred_scurve": [v["f_pred_scurve"] for v in obs],
        "n_pred_scurve": [v["n_pred_scurve"] for v in obs],
    }
    explain_F = {k: {"spearman": _spearman(x, y_F), "r2_linear": _r2_linear(x, y_F)} for k, x in predictors.items()}
    explain_N = {k: {"spearman": _spearman(x, y_N), "r2_linear": _r2_linear(x, y_N)} for k, x in predictors.items()}
    explain_F["f_pred_scurve"]["r2_identity"] = _r2_identity(predictors["f_pred_scurve"], y_F)
    explain_N["n_pred_scurve"]["r2_identity"] = _r2_identity(predictors["n_pred_scurve"], y_N)

    # Within-trial Spearman across the 7 selectors (median over trials)
    within_N: dict[str, float | None] = {}
    for pname in ("rho", "proj_full", "cos_full", "coherence", "dot_grad_mid", "n_pred_scurve"):
        rhos = []
        for r in rows:
            sv = list(r["selectors"].values())
            if len(sv) >= 4:
                c = _spearman([v[pname] for v in sv], [v["N"] for v in sv])
                if c is not None and math.isfinite(c):
                    rhos.append(c)
        within_N[pname] = float(np.median(rhos)) if rhos else None

    return {
        "path_summary": {
            "alphas": alphas, "mean_m": mean_m, "mean_F": mean_F, "mean_grad_norm": mean_gnorm,
            "mean_dir_deriv": mean_dderiv, "mean_dir_deriv_norm": mean_dderiv_norm,
            "median_alpha_zero": float(np.median(az)) if az else None,
            "zero_crossing_share": len(az) / len(rows),
            "median_alpha_peak_deriv": float(np.median(ap)),
            "median_s_curve_ratio": float(np.median(sr)),
        },
        "per_selector": per_sel,
        "explain_F": explain_F,
        "explain_N": explain_N,
        "within_trial_spearman_N": within_N,
    }


def run(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for target in cfg["targets"]:
        res = _measure_target(ctx, target, cfg)
        all_rows.extend(res["rows"])
        summaries[res["key"]] = summarize_target(res["rows"], list(cfg["selectors"]))
        meta[res["key"]] = {k: v for k, v in res.items() if k != "rows"}
    write_results_zip(ctx.run.path, {"trials.jsonl": "".join(json.dumps(x, sort_keys=True, default=S2._jsonable) + "\n" for x in all_rows)})
    report = {"targets": meta, "summaries": summaries}
    return Outcome(status="PASS", summary=_summary(report, cfg), report=report, send_back=["results.zip"])


def _summary(report: dict[str, Any], cfg: dict[str, Any]) -> str:
    lines = [
        "## What ran", "",
        "path-mechanism (`README.md`), descriptive diagnostic: 1D full-patch path profile and per-selector geometric/remainder analysis.",
        "",
    ]
    for key, s in report["summaries"].items():
        m = report["targets"][key]
        ps = s["path_summary"]
        lines += [
            f"## {key} ({m['cell']}, {m['n_pairs']} pairs, {m['n_trials']} trials, {m['seconds']:.1f}s, parity {m['parity_max']:.2e})", "",
            f"- Median decision-boundary crossing $\\alpha_0$: **{ps['median_alpha_zero']:.3f}** (crosses 0 on {ps['zero_crossing_share']:.0%} of trials)",
            f"- Median peak directional-derivative location $\\alpha_{{\\text{{peak}}}}$: **{ps['median_alpha_peak_deriv']:.3f}** (median peak/source ratio: **{ps['median_s_curve_ratio']:.1f}x**)",
            "",
            "| Selector | F | U | N | rho | cos_FULL | proj_FULL | coherence | dot(g_0) | dot(g_0.5) | F_FULL(proj) | N_pred |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sel, v in s["per_selector"].items():
            lines.append(
                f"| {sel} | {v['F']:.3f} | {v['U']:.3f} | {v['N']:.3f} | {v['rho']:.3f} | {v['cos_full']:.3f} | "
                f"{v['proj_full']:.3f} | {v['coherence']:.2f} | {v['dot_grad_src']:.3f} | {v['dot_grad_mid']:.3f} | "
                f"{v['f_pred_scurve']:.3f} | {v['n_pred_scurve']:.3f} |"
            )
        en = s["explain_N"]
        wt = s["within_trial_spearman_N"]
        lines += [
            "",
            f"- Explaining $N_k$ (pooled Spearman / $R^2$): "
            f"`rho` {en['rho']['spearman']:.3f}/{en['rho']['r2_linear']:.3f}, "
            f"`proj_full` {en['proj_full']['spearman']:.3f}/{en['proj_full']['r2_linear']:.3f}, "
            f"`dot_grad_mid` {en['dot_grad_mid']['spearman']:.3f}/{en['dot_grad_mid']['r2_linear']:.3f}, "
            f"`n_pred_scurve` {en['n_pred_scurve']['spearman']:.3f}/{en['n_pred_scurve']['r2_linear']:.3f} (zero-param $R^2$ {en['n_pred_scurve']['r2_identity']:.3f})",
            f"- Within-trial median Spearman with $N_k$: "
            f"`rho` {wt['rho']:.3f}, `proj_full` {wt['proj_full']:.3f}, `dot_grad_mid` {wt['dot_grad_mid']:.3f}, `n_pred_scurve` {wt['n_pred_scurve']:.3f}",
            "",
        ]
    lines += ["## Next step", "", "Send back `runs/mechanism` via `scripts/sendback.sh`."]
    return "\n".join(lines) + "\n"
