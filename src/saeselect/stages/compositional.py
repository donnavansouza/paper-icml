"""``python -m saeselect compositional``: compositional, prospective compositional & reasoning benchmark (R7 IOI + R8 Numerical Comparison; README.md).

    python -m saeselect compositional --config configs/extensions/compositional.yaml --model configs/models/<m>.yaml --phase dev --out runs/a55-dev-<m>-01 --device cuda
    python -m saeselect compositional --config configs/extensions/compositional.yaml --phase test --frozen runs/a55-dev-<m>-01/frozen_protocol.json \
        --out runs/a55-test-<m>-01 --device cuda

Builds disjoint dev/test pairs for R7 (Indirect Object Identification) and R8 (Numerical Comparison with Entity Binding)
directly with the checkpoint's tokenizer (asserting exact position-by-position token alignment between source and donor),
then runs the full Stage 2 protocol with all seven signals (NORM, LL-OUT, TL-OUT, JL-OUT, ATP, MID, IG) plus ORACLE in one pass.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from saeselect import artifacts as A
from saeselect import lens as L
from saeselect import signals as S
from saeselect.hooks import EditSpec
from saeselect.interventions import candidate_pool
from saeselect.models import load_model
from saeselect.patching import PatchEvaluator, as_ids, clean_run, margin_gradient
from saeselect.provenance import EngineeringFailed, RunContractError, json_hash, seal_protocol, sha256_file, utc_now
from saeselect.readout import AnswerSets, answer_margin, logits_fp32, output_direction
from saeselect.results import write_results_zip
from saeselect.runner import Outcome, RunContext
from saeselect.stages import midpoint as M
from saeselect.stages import selection as S2
from saeselect.stages.equal_size import correct_family, family_test
from saeselect.stages.joint_selection import path_gradient, scores_from_gradient


@dataclass
class CompTrial:
    key: str
    relation: str
    pair: str
    template: str
    direction: str
    src_ids: list[int]
    don_ids: list[int]
    concept_positions: list[int]
    readout_position: int
    answers: AnswerSets
    src_answer: str
    don_answer: str


def _encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=True))


def _single_token_names(tokenizer, names: list[str]) -> list[str]:
    """Keeps names whose leading-space form ``' ' + name`` is a single token (so IOI and R8 prompts align token-for-token)."""
    kept = []
    seen_ids = set()
    for n in names:
        ids = tokenizer.encode(" " + n, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in seen_ids:
            seen_ids.add(ids[0])
            kept.append(n)
    return kept


def _answer_set(tokenizer, name: str) -> tuple[int, ...]:
    ids = []
    for variant in (f" {name}", name):
        toks = tokenizer.encode(variant, add_special_tokens=False)
        if len(toks) == 1 and toks[0] not in ids:
            ids.append(toks[0])
    return tuple(ids)


def _diff_positions(a: list[int], b: list[int]) -> list[int]:
    if len(a) != len(b):
        return []
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def build_compositional_trials(tokenizer, cfg: dict[str, Any], *, phase: str) -> dict[str, list[CompTrial]]:
    """Deterministically builds disjoint dev/test CompTrials for R7_ioi and R8_num_comp with exact token alignment."""
    rng = np.random.default_rng(int(cfg["seed"]))
    names = _single_token_names(tokenizer, list(cfg["names"]))
    n_dev, n_test = int(cfg["n_dev_pairs"]), int(cfg["n_test_pairs"])
    need_pairs = n_dev + n_test
    if len(names) < 2 * need_pairs:
        raise EngineeringFailed("pairs", f"only {len(names)} single-token names available; need {2 * need_pairs} for {need_pairs} disjoint pairs")
    perm = [names[i] for i in rng.permutation(len(names))]
    all_pairs = [(perm[2 * i], perm[2 * i + 1]) for i in range(need_pairs)]
    split_pairs = all_pairs[:n_dev] if phase == "dev" else all_pairs[n_dev:need_pairs]

    # Filter number pairs to equal token count under this tokenizer
    valid_nums = []
    for lo, hi in cfg["number_pairs"]:
        if len(tokenizer.encode(f" {lo}", add_special_tokens=False)) == len(tokenizer.encode(f" {hi}", add_special_tokens=False)):
            valid_nums.append((int(lo), int(hi)))
    if not valid_nums:
        raise EngineeringFailed("numbers", "no equal-token-count number pairs for this tokenizer")

    out: dict[str, list[CompTrial]] = {"R7_ioi": [], "R8_num_comp": []}
    for pi, (na, nb) in enumerate(split_pairs):
        pair_id = f"{na}|{nb}"
        ans_a, ans_b = _answer_set(tokenizer, na), _answer_set(tokenizer, nb)
        if not ans_a or not ans_b or set(ans_a) & set(ans_b):
            continue

        # R7_ioi: source has S2=A (ans B), donor has S2=B (ans A) for dir "A->B", and reverse for "B->A"
        for tname, tpl in cfg["tasks"]["R7_ioi"]["templates"].items():
            p_s2_a = _encode(tokenizer, tpl.format(A=na, B=nb, S2=na))
            p_s2_b = _encode(tokenizer, tpl.format(A=na, B=nb, S2=nb))
            pos = _diff_positions(p_s2_a, p_s2_b)
            if not pos or 0 in pos:
                continue
            ro = len(p_s2_a) - 1
            out["R7_ioi"].append(CompTrial(
                key=f"R7_ioi|{pair_id}|{tname}|BtoA", relation="R7_ioi", pair=pair_id, template=tname, direction="BtoA",
                src_ids=p_s2_a, don_ids=p_s2_b, concept_positions=pos, readout_position=ro,
                answers=AnswerSets(plus=ans_a, minus=ans_b), src_answer=nb, don_answer=na,
            ))
            out["R7_ioi"].append(CompTrial(
                key=f"R7_ioi|{pair_id}|{tname}|AtoB", relation="R7_ioi", pair=pair_id, template=tname, direction="AtoB",
                src_ids=p_s2_b, don_ids=p_s2_a, concept_positions=pos, readout_position=ro,
                answers=AnswerSets(plus=ans_b, minus=ans_a), src_answer=na, don_answer=nb,
            ))

        # R8_num_comp: source has (lo, hi) -> ans B, donor has (hi, lo) -> ans A
        lo, hi = valid_nums[(pi + (0 if phase == "dev" else n_dev)) % len(valid_nums)]
        for tname, tpl in cfg["tasks"]["R8_num_comp"]["templates"].items():
            p_lo_hi = _encode(tokenizer, tpl.format(A=na, B=nb, n1=lo, n2=hi))
            p_hi_lo = _encode(tokenizer, tpl.format(A=na, B=nb, n1=hi, n2=lo))
            pos = _diff_positions(p_lo_hi, p_hi_lo)
            if not pos or 0 in pos:
                continue
            ro = len(p_lo_hi) - 1
            out["R8_num_comp"].append(CompTrial(
                key=f"R8_num_comp|{pair_id}|{tname}|BtoA", relation="R8_num_comp", pair=pair_id, template=tname, direction="BtoA",
                src_ids=p_lo_hi, don_ids=p_hi_lo, concept_positions=pos, readout_position=ro,
                answers=AnswerSets(plus=ans_a, minus=ans_b), src_answer=nb, don_answer=na,
            ))
            out["R8_num_comp"].append(CompTrial(
                key=f"R8_num_comp|{pair_id}|{tname}|AtoB", relation="R8_num_comp", pair=pair_id, template=tname, direction="AtoB",
                src_ids=p_hi_lo, don_ids=p_lo_hi, concept_positions=pos, readout_position=ro,
                answers=AnswerSets(plus=ans_b, minus=ans_a), src_answer=na, don_answer=nb,
            ))
    return out


class _PromptView:
    """Lightweight prompt view compatible with path_gradient / scores_from_gradient."""

    def __init__(self, handle, sae, t: CompTrial, layer: int, site: str, acts_src, acts_don, h_final,
                 *, causal: str, strategy: str, batch_size: int):
        self.t, self.layer, self.ids = t, layer, t.src_ids
        self.positions = t.concept_positions if site == "concept" else [t.readout_position]
        self.readout = t.readout_position
        self.h_final = h_final
        h_src = acts_src.to(sae.device)
        h_don = acts_don.to(sae.device)
        da_full = sae.encode(h_don) - sae.encode(h_src)
        pool = candidate_pool(da_full)
        self.pool = pool.tolist()
        self.col = {f: j for j, f in enumerate(self.pool)}
        self.da = da_full.index_select(1, pool)
        self.W = sae.W_dec.index_select(0, pool)
        self.full = (h_don - h_src).float()
        self.ev = PatchEvaluator(handle, as_ids(self.ids, handle.device), t.answers, readout=self.readout,
                                 mode=causal, strategy=strategy, batch_size=batch_size)

    def eff(self, feats) -> tuple[int, ...]:
        return tuple(sorted(f for f in feats if f in self.col))

    def evaluate(self, sets: list[tuple[int, ...]]):
        specs = []
        for feats in sets:
            c = torch.as_tensor([self.col[f] for f in feats], dtype=torch.long, device=self.da.device)
            specs.append([EditSpec(layer=self.layer, positions=self.positions, delta=self.da.index_select(1, c) @ self.W.index_select(0, c))])
        return self.ev.evaluate(specs)


def _format_gate(handle, trials: list[CompTrial], causal: str, fg_cfg: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """Checks answerability and answer mass per template; keeps templates passing both thresholds."""
    by_tpl: dict[str, list[CompTrial]] = {}
    for t in trials:
        by_tpl.setdefault(t.template, []).append(t)
    kept, stats_out = [], {}
    for tname, sub in sorted(by_tpl.items()):
        ok, masses = [], []
        for t in sub:
            _, hf_src = clean_run(handle, as_ids(t.src_ids, handle.device), [], mode=causal)
            _, hf_don = clean_run(handle, as_ids(t.don_ids, handle.device), [], mode=causal)
            m_src = float(answer_margin(hf_src[t.readout_position], handle.head, t.answers))
            m_don = float(answer_margin(hf_don[t.readout_position], handle.head, t.answers))
            ans_idx = list(t.answers.plus) + list(t.answers.minus)
            mass_s = float(torch.softmax(logits_fp32(hf_src[t.readout_position], handle.head), dim=-1)[ans_idx].sum().item())
            mass_d = float(torch.softmax(logits_fp32(hf_don[t.readout_position], handle.head), dim=-1)[ans_idx].sum().item())
            ok.append(m_src < 0.0 and m_don > 0.0)
            masses.extend([mass_s, mass_d])
        share = float(np.mean(ok)) if ok else 0.0
        med_mass = float(np.median(masses)) if masses else 0.0
        passed = share >= float(fg_cfg["min_answerable_share"]) and med_mass >= float(fg_cfg["min_median_answer_mass"])
        stats_out[tname] = {"answerable_share": share, "median_answer_mass": med_mass, "passed": passed}
        if passed:
            kept.append(tname)
    return kept, stats_out


def _lens_score_view(pv: _PromptView, handle, mat: torch.Tensor | None) -> dict[int, float]:
    hf = pv.h_final.to(handle.device)
    w = output_direction(hf, handle.head, pv.t.answers)
    s = L.lens_sensitivity(w, hf, handle.head, mat)
    ds = L.direction_scores(pv.W, s)
    da_sum = pv.da.float().sum(dim=0).to(ds.device)
    return {f: float(v) for f, v in zip(pv.pool, (da_sum * ds).detach().cpu().tolist())}


def _norm_score_view(pv: _PromptView) -> dict[int, float]:
    wn = pv.W.float().norm(dim=1)
    vals = (pv.da.float().abs().sum(dim=0) * wn).detach().cpu().tolist()
    return {f: float(v) for f, v in zip(pv.pool, vals)}


def run(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    if ctx.phase not in ("dev", "test"):
        raise RunContractError("compositional needs --phase dev or --phase test")
    if ctx.phase == "test" and json_hash(cfg) != json_hash(ctx.frozen["config"]):
        raise RunContractError("--config differs from the frozen protocol; a change needs an amendment")
    model_cfg = ctx.model_config if ctx.phase == "dev" else ctx.frozen["model"]
    if not model_cfg:
        raise RunContractError("compositional dev requires --model configs/models/<model>.yaml")
    name = model_cfg["name"]
    s0_dir = Path(cfg["stage0_runs"][name])
    s0 = ctx.load_upstream(s0_dir / "stage0_decisions.json")
    causal = s0.get("causal_mode", s0["precision_mode"])
    grad_mode = s0.get("gradient_mode", s0["precision_mode"])
    checkpointed = s0.get("backward") == "checkpointed"
    strategy = {(True, True): "batched_suffix", (True, False): "batched", (False, True): "suffix", (False, False): "serial"}[
        (bool(s0["batching_allowed"]), bool(s0["suffix_caching_allowed"]))]
    batch_size = int(s0.get("batch_size", 8))
    ks = sorted(int(k) for k in cfg["k_grid"])
    floor = float(cfg["m2_min_full_gain"])
    n_ig = int(cfg["ig_steps"])

    handle = load_model(model_cfg, device=ctx.device)
    jl_lens = A.load_lens_for(model_cfg, d_model=handle.d_model, n_layers=handle.n_layers)
    tl_path = Path(cfg["translators"][name]) if (cfg.get("translators") or {}).get(name) else None
    tl_lens = L.load_lens_file(str(tl_path)) if (tl_path and tl_path.exists()) else None
    tl_sha = sha256_file(tl_path) if (tl_path and tl_path.exists()) else None

    all_trials = build_compositional_trials(handle.tokenizer, cfg, phase=ctx.phase)
    if ctx.limit is not None:
        for rel, sub in all_trials.items():
            keep_pairs = sorted({t.pair for t in sub})[: ctx.limit]
            all_trials[rel] = [t for t in sub if t.pair in keep_pairs]

    usable_layers = sorted(int(l) for l in s0["sae"])
    if ctx.phase == "dev":
        active_templates: dict[str, list[str]] = {}
        format_report: dict[str, Any] = {}
        for rel, sub in all_trials.items():
            kept, st = _format_gate(handle, sub, causal, cfg["format_gate"])
            format_report[rel] = st
            if len(kept) >= 2:  # need at least 2 templates for cross-template support
                active_templates[rel] = kept
    else:
        active_templates = ctx.frozen["active_templates"]
        format_report = {}

    # Cache clean forwards for all active trials
    clean_cache: dict[tuple[int, ...], tuple[dict[int, torch.Tensor], torch.Tensor]] = {}

    def get_clean(ids: list[int]):
        k = tuple(ids)
        if k not in clean_cache:
            acts, hf = clean_run(handle, as_ids(ids, handle.device), usable_layers, mode=causal)
            clean_cache[k] = ({l: acts[l].float().cpu() for l in usable_layers}, hf.float().cpu())
        return clean_cache[k]

    # Eligibility check on dev (or load frozen eligible cells per task)
    if ctx.phase == "dev":
        eligible_by_rel: dict[str, list[str]] = {}
        r_full_report: dict[str, dict[str, float]] = {}
        for rel, tpls in active_templates.items():
            sub = [t for t in all_trials[rel] if t.template in tpls]
            elig, rmed = [], {}
            for layer in usable_layers:
                for site in ("concept", "readout"):
                    rfs = []
                    for t in sub:
                        a_s, hf_s = get_clean(t.src_ids)
                        a_d, hf_d = get_clean(t.don_ids)
                        m_s = float(answer_margin(hf_s[t.readout_position], handle.head, t.answers))
                        m_d = float(answer_margin(hf_d[t.readout_position], handle.head, t.answers))
                        if not (m_s < 0.0 and m_d > 0.0) or (m_d - m_s) < 1e-3:
                            continue
                        pos = t.concept_positions if site == "concept" else [t.readout_position]
                        delta = (a_d[layer][pos] - a_s[layer][pos]).to(handle.device)
                        ev = PatchEvaluator(handle, as_ids(t.src_ids, handle.device), t.answers, readout=t.readout_position, mode=causal, strategy="serial")
                        m_full = ev.evaluate([[EditSpec(layer=layer, positions=pos, delta=delta)]])[0].margin
                        rfs.append((m_full - m_s) / (m_d - m_s))
                    med = float(np.median(rfs)) if rfs else 0.0
                    cell = f"{layer}/{site}"
                    rmed[cell] = med
                    if med >= float(cfg["eligibility"]["min_median_r_full"]):
                        elig.append(cell)
            eligible_by_rel[rel] = elig
            r_full_report[rel] = rmed
    else:
        eligible_by_rel = ctx.frozen["eligible_by_rel"]
        r_full_report = {}

    signals_list = ["NORM", "LL-OUT", *(["TL-OUT"] if tl_lens is not None else []), "JL-OUT", "ATP", "MID", "IG", "ORACLE"]
    out_rows: list[dict[str, Any]] = []
    t0_all = time.perf_counter()

    for layer in usable_layers:
        cells_here = [(rel, site) for rel, cells in eligible_by_rel.items() for c in cells
                      if int(c.split("/")[0]) == layer for site in [c.split("/")[1]]]
        if not cells_here:
            continue
        u = s0["sae"][str(layer)]
        sae = A.load_sae_for(model_cfg, layer=layer, width=u["width"], l0=u["l0"], d_model=handle.d_model, suffix=u.get("suffix", ""),
                             device=ctx.device, convention=u.get("convention"), repo_id=u.get("repo_id"), revision=u.get("revision"))
        J_mat = jl_lens.J(layer, device=ctx.device)
        TL_mat = tl_lens.J(layer, device=ctx.device) if (tl_lens is not None and layer in tl_lens.jacobians) else None

        for rel, site in cells_here:
            tpls = active_templates[rel]
            sub = [t for t in all_trials[rel] if t.template in tpls]
            # Filter to answerable trials (m_clean < 0 < m_don)
            views: dict[tuple[str, str, str], _PromptView] = {}
            margins: dict[str, tuple[float, float, float]] = {}
            for t in sub:
                a_s, hf_s = get_clean(t.src_ids)
                a_d, hf_d = get_clean(t.don_ids)
                m_s = float(answer_margin(hf_s[t.readout_position], handle.head, t.answers))
                m_d = float(answer_margin(hf_d[t.readout_position], handle.head, t.answers))
                if not (m_s < 0.0 and m_d > 0.0):
                    continue
                pos = t.concept_positions if site == "concept" else [t.readout_position]
                pv = _PromptView(handle, sae, t, layer, site, a_s[layer][pos], a_d[layer][pos], hf_s[t.readout_position],
                                 causal=causal, strategy=strategy, batch_size=batch_size)
                m_full = pv.ev.evaluate([[EditSpec(layer=layer, positions=pos, delta=pv.full)]])[0].margin
                views[(t.pair, t.direction, t.template)] = pv
                margins[t.key] = (m_s, m_d, m_full)

            # Cache per-prompt signal scores
            sig_cache: dict[str, dict[str, dict[int, float]]] = {}

            def scores_of(pv: _PromptView) -> dict[str, dict[int, float]]:
                if pv.t.key not in sig_cache:
                    sc: dict[str, dict[int, float]] = {
                        "NORM": _norm_score_view(pv),
                        "LL-OUT": _lens_score_view(pv, handle, None),
                        "JL-OUT": _lens_score_view(pv, handle, J_mat),
                    }
                    if TL_mat is not None:
                        sc["TL-OUT"] = _lens_score_view(pv, handle, TL_mat)
                    _, g0 = margin_gradient(handle, as_ids(pv.ids, handle.device), layer, pv.t.answers, readout=pv.readout,
                                            mode=grad_mode, checkpointed=checkpointed)
                    sc["ATP"] = scores_from_gradient(pv, g0[pv.positions])
                    g_mid = path_gradient(handle, pv, layer, n_steps=1, mode=grad_mode, checkpointed=checkpointed)
                    sc["MID"] = scores_from_gradient(pv, g_mid)
                    g_ig = path_gradient(handle, pv, layer, n_steps=n_ig, mode=grad_mode, checkpointed=checkpointed)
                    sc["IG"] = scores_from_gradient(pv, g_ig)
                    sig_cache[pv.t.key] = sc
                return sig_cache[pv.t.key]

            for (pair, direction, tpl), ev in sorted(views.items()):
                sup = [views[(pair, direction, st)] for st in tpls if st != tpl and (pair, direction, st) in views]
                if not sup:
                    continue
                m_clean, m_don, m_full = margins[ev.t.key]
                full_gain = m_full - m_clean
                if full_gain < floor:
                    continue
                # Single-feature effects e_i on evaluation prompt (batched)
                singles = [(f,) for f in ev.pool]
                s_res = ev.evaluate(singles) if singles else []
                effects = {f: float(res.margin - m_clean) for f, res in zip(ev.pool, s_res)}
                universe = sorted(set().union(*[set(x.pool) for x in sup]))

                sup_scores: dict[str, dict[int, float]] = {}
                for sname in [x for x in signals_list if x != "ORACLE"]:
                    sup_scores[sname] = S.support_scores(scores_of(x)[sname] for x in sup)
                sup_scores["ORACLE"] = effects

                selected_map: dict[str, dict[str, list[int]]] = {}
                active_map: dict[str, dict[str, tuple[int, ...]]] = {}
                for sname in signals_list:
                    univ = ev.pool if sname == "ORACLE" else universe
                    selected_map[sname] = {str(k): S.select_top(sup_scores[sname], k, univ) for k in ks}
                    active_map[sname] = {str(k): ev.eff(selected_map[sname][str(k)]) for k in ks}

                wanted = sorted({e for per in active_map.values() for e in per.values() if e})
                res_map = dict(zip(wanted, ev.evaluate(wanted))) if wanted else {}
                sets_out: dict[str, dict[str, Any]] = {}
                metrics_out: dict[str, Any] = {}
                for sname in signals_list:
                    sets_out[sname] = {}
                    for k in ks:
                        e = active_map[sname][str(k)]
                        margin = res_map[e].margin if e else m_clean
                        sets_out[sname][str(k)] = {"selected": selected_map[sname][str(k)], "active": list(e),
                                                   "margin": float(margin), "F": S.recovery(margin, m_clean, m_full)}
                    metrics_out[sname] = S.ranking_metrics(sup_scores[sname], effects, ks=[])["M1"]

                out_rows.append({
                    "trial": ev.t.key, "relation": rel, "pair": pair, "template": tpl, "direction": direction,
                    "layer": layer, "site": site, "full_gain": full_gain,
                    "m": {"clean": m_clean, "donor": m_don, "FULL": m_full},
                    "sets": sets_out, "metrics": metrics_out, "effects": {str(f): v for f, v in effects.items()},
                })
        del sae
        S2._free()

    del handle
    S2._free()
    elapsed = time.perf_counter() - t0_all
    write_results_zip(ctx.run.path, {"trials.jsonl": "".join(json.dumps(x, sort_keys=True, default=S2._jsonable) + "\n" for x in out_rows)})

    # Derive primary_k and toolkit choices on dev, or load from frozen protocol
    pcfg_stat = {"m2_min_full_gain": floor, "analysis": cfg["analysis"]}
    if ctx.phase == "dev":
        pk = max(ks)
        for k in ks:
            vals = [r["sets"]["ORACLE"][str(k)]["F"] for r in out_rows if r["sets"]["ORACLE"][str(k)]["F"] is not None]
            if vals and float(np.median(vals)) >= 0.5:
                pk = k
                break
        tk_cfg = dict(cfg["toolkits"])
        if tl_lens is None:
            tk_cfg["no_gradient"] = {"base": ["NORM", "LL-OUT"], "with_jl": ["NORM", "LL-OUT", "JL-OUT"]}
        choices = {tier: S2.toolkit_choices(out_rows, pcfg_stat, tk_cfg[tier], pk=pk) for tier in tk_cfg}
    else:
        pk = int(ctx.frozen["primary_k"])
        choices = ctx.frozen["toolkit_choices"]

    # Prospective analysis family
    analysis: dict[str, Any] = {"family": {}, "per_task": {}, "means": {}}
    seed = int(cfg["seed"])
    sesoi = cfg["analysis"]["sesoi"]

    def m1_diff(a, b):
        return lambda r: None if r["metrics"].get(a) is None or r["metrics"].get(b) is None else r["metrics"][a] - r["metrics"][b]

    def run_block(sub: list[dict[str, Any]], tag: str) -> dict[str, Any]:
        blk: dict[str, Any] = {}
        pairs_m1 = [("JL-OUT", "LL-OUT"), ("ATP", "JL-OUT")]
        pairs_f = [("JL-OUT", "LL-OUT"), ("ATP", "JL-OUT"), ("MID", "ATP"), ("MID", "JL-OUT"), ("IG", "MID")]
        if tl_lens is not None:
            pairs_m1.extend([("JL-OUT", "TL-OUT"), ("TL-OUT", "LL-OUT")])
            pairs_f.extend([("JL-OUT", "TL-OUT"), ("TL-OUT", "LL-OUT"), ("MID", "TL-OUT")])
        for a, b in pairs_m1:
            blk[f"{a} - {b} (M1)"] = family_test(sub, m1_diff(a, b), sesoi=sesoi["M1"], cfg=pcfg_stat, seed=S2._hseed(seed, tag, "M1", a, b), sign=1)
        for a, b in pairs_f:
            blk[f"{a} - {b} (F at k = {pk})"] = family_test(sub, M.f_diff(a, b, pk, floor), sesoi=sesoi["M2"], cfg=pcfg_stat, seed=S2._hseed(seed, tag, "F", a, b), sign=1)
        for tier in choices:
            blk[f"toolkit {tier} with JL-OUT - without (F at k = {pk})"] = family_test(
                sub, M.toolkit_diff(choices[tier], pk, floor), sesoi=sesoi["M2"], cfg=pcfg_stat, seed=S2._hseed(seed, tag, "tk", tier), sign=1)
        return blk

    analysis["family"] = run_block(out_rows, "pooled")
    kw = {"holm_alpha": float(cfg["analysis"]["holm_alpha"]), "margin_alpha": float(cfg["analysis"]["margin_alpha"]),
          "tost_alpha": float(cfg["analysis"]["tost_alpha"])}
    correct_family(analysis["family"], **kw)
    for v in analysis["family"].values():
        if v:
            v["adjusted_verdict"] = M.adjusted_verdict(v)
    for rel in sorted({r["relation"] for r in out_rows}):
        sub = [r for r in out_rows if r["relation"] == rel]
        analysis["per_task"][rel] = S2._strip(run_block(sub, rel))
        analysis["means"][rel] = {
            s: {"M1": S2._pair_mean(sub, lambda r, s=s: r["metrics"].get(s)),
                "F": S2._pair_mean(sub, lambda r, s=s: S2._F_at(r, s, pk))}
            for s in signals_list
        }
    analysis = S2._strip(analysis)

    report = json.loads(json.dumps({
        "phase": ctx.phase, "model": name, "primary_k": pk,
        "active_templates": active_templates, "eligible_by_rel": eligible_by_rel,
        "format_gate": format_report, "r_full_dev": r_full_report,
        "tl_translators_sha256": tl_sha, "n_trials": len(out_rows), "seconds": elapsed,
        "toolkit_choices": choices, "analysis": analysis,
    }, default=S2._jsonable))
    summary = _summary(report, signals_list)
    if ctx.phase == "dev":
        protocol = {"stage": "compositional", "smoke": ctx.smoke, "code_commit": ctx.git.get("commit"),
                    "source_run": ctx.run.path.as_posix(), "created_at": utc_now(), "config": cfg, "model": model_cfg,
                    "active_templates": active_templates, "eligible_by_rel": eligible_by_rel, "primary_k": pk,
                    "tl_translators_sha256": tl_sha, "toolkit_choices": choices}
        frozen_protocol = seal_protocol(protocol)
        ctx.run.write_json("frozen_protocol.json", frozen_protocol)
        report["frozen_protocol_hash"] = frozen_protocol["protocol_hash"]
        return Outcome(status="FROZEN_AWAITING_APPROVAL", summary=summary, report=report, send_back=["frozen_protocol.json", "results.zip"])
    return Outcome(status="PASS", summary=summary, report=report, send_back=["results.zip"])


def _summary(report: dict[str, Any], signals_list: list[str]) -> str:
    a = report["analysis"]
    lines = [
        f"# Compositional & Reasoning Benchmark (R7 IOI + R8 Numerical Comparison), `{report['model']}`, {report['phase']}", "",
        f"Primary k = {report['primary_k']}, {report['n_trials']} trial-cells, {report['seconds']:.0f}s. Eligible cells: {report['eligible_by_rel']}.", "",
        "## Prospective Primary Family (pooled, Holm-corrected)", "",
        "| Contrast | Estimate [95%] | Adjusted verdict |", "|---|---|---|",
    ]
    for k, v in a["family"].items():
        if v:
            lines.append(f"| {k} | {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['adjusted_verdict']} |")
    for rel, means in a["means"].items():
        lines += ["", f"## {rel} means (M1 / F at k = {report['primary_k']})", "", "| Signal | M1 | F |", "|---|---:|---:|"]
        for s in signals_list:
            m1, f = means[s]["M1"], means[s]["F"]
            lines.append(f"| {s} | {('n/a' if m1 is None else f'{m1:.3f}')} | {('n/a' if f is None else f'{f:.3f}')} |")
    return "\n".join(lines) + "\n"
