"""``python -m saeselect fit-tuned-lens`` and ``python -m saeselect tuned-lens``: tuned-lens, Tuned Lens comparison (README.md).

Fits per-layer affine translators T_l(h) = (I + W_l) h + b_l on Wikitext-103 (same-position KL to final logits) for each
checkpoint's eligible layers, then evaluates TL-OUT = sum_p delta_a_i(p) * (g^T W_U D A_l d_i) beside LL-OUT (I), JL-OUT (J_l),
and MID (midpoint) across all eligible cells of both Stage 2 parents.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from saeselect import artifacts as A
from saeselect import lens as L
from saeselect import signals as S
from saeselect.hooks import ResidualRecorder
from saeselect.models import load_model, precision_mode
from saeselect.patching import as_ids
from saeselect.provenance import EngineeringFailed, RunContractError, json_hash, seal_protocol, sha256_file, utc_now
from saeselect.readout import logits_fp32, output_direction
from saeselect.results import write_results_zip
from saeselect.runner import Outcome, RunContext
from saeselect.stages import integrated_gradients as G
from saeselect.stages import midpoint as M
from saeselect.stages import selection as S2
from saeselect.stages.equal_size import _cell, correct_family, family_test
from saeselect.stages.joint_selection import Prompt

SIGNAL = "TL-OUT"


# --------------------------------------------------------------------------
# Step 1: Fit Tuned Lens translators (T_l(h) = h + W_l h + b_l)
# --------------------------------------------------------------------------


def _sample_wikitext_sequences(tokenizer, *, dataset: str, config: str, split: str,
                               n_total: int, seq_len: int, seed: int) -> list[list[int]]:
    """Tokenizes non-empty Wikitext paragraphs into ``n_total`` sequences of ``seq_len`` tokens (with BOS)."""
    from datasets import load_dataset

    ds = load_dataset(dataset, config, split=split)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds))
    bos = tokenizer.bos_token_id
    buf: list[int] = []
    seqs: list[list[int]] = []
    for idx in order:
        text = (ds[int(idx)].get("text") or "").strip()
        if len(text) < 80 or text.startswith("="):
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        while len(buf) >= (seq_len - (1 if bos is not None else 0)) and len(seqs) < n_total:
            take = seq_len - (1 if bos is not None else 0)
            chunk = ([bos] if bos is not None else []) + buf[:take]
            buf = buf[take:]
            seqs.append(chunk)
        if len(seqs) >= n_total:
            break
    if len(seqs) < n_total:
        raise EngineeringFailed("wikitext", f"only collected {len(seqs)} sequences of length {seq_len} (needed {n_total})")
    return seqs


def collect_residuals(handle, seqs: list[list[int]], layers: list[int]) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Runs forward passes on ``seqs`` (no grad, BF16) and collects non-BOS residuals at ``layers`` and the final layer."""
    last = handle.n_layers - 1
    want = sorted(set(layers) | {last})
    by_layer: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    finals: list[torch.Tensor] = []
    for ids in seqs:
        t = as_ids(ids, handle.device)
        with torch.no_grad(), precision_mode(handle, "bf16"), ResidualRecorder(handle.layers, at=want) as rec:
            handle.forward(t)
        for l in layers:
            by_layer[l].append(rec.activations[l][0, 1:].detach().to("cpu", dtype=torch.bfloat16))
        finals.append(rec.activations[last][0, 1:].detach().to("cpu", dtype=torch.bfloat16))
    return {l: torch.cat(vs, dim=0) for l, vs in by_layer.items()}, torch.cat(finals, dim=0)


def _kl_batch(h_in: torch.Tensor, h_fin: torch.Tensor, head, *, W: torch.Tensor | None, b: torch.Tensor | None) -> torch.Tensor:
    """Mean token-level KL(P_final || P_translated) in FP32."""
    with torch.no_grad():
        log_p = F.log_softmax(logits_fp32(h_fin, head), dim=-1)
        p = log_p.exp()
    h = h_in.float()
    if W is not None and b is not None:
        h = h + h @ W.T + b
    log_q = F.log_softmax(logits_fp32(h, head), dim=-1)
    return (p * (log_p - log_q)).sum(dim=-1).mean()


def fit_layer_translator(h_train: torch.Tensor, fin_train: torch.Tensor, h_val: torch.Tensor, fin_val: torch.Tensor,
                         head, *, steps: int, batch_tokens: int, lr: float, weight_decay: float,
                         device: str, seed: int) -> dict[str, Any]:
    """Fits T(h) = h + W h + b minimizing KL(P_final || P_T) with W=0, b=0 init. Returns A = I + W, b, and val KLs."""
    d = h_train.shape[1]
    dev = torch.device(device)
    gen = torch.Generator().manual_seed(seed)

    def eval_kl(W_cur, b_cur) -> float:
        losses = []
        n_val = h_val.shape[0]
        with torch.no_grad():
            for start in range(0, n_val, batch_tokens):
                sl = slice(start, min(start + batch_tokens, n_val))
                losses.append(float(_kl_batch(h_val[sl].to(dev), fin_val[sl].to(dev), head, W=W_cur, b=b_cur).item()))
        return float(np.mean(losses))

    kl_logit = eval_kl(None, None)
    W = torch.zeros((d, d), dtype=torch.float32, device=dev, requires_grad=True)
    b = torch.zeros((d,), dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    n_train = h_train.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n_train, (min(batch_tokens, n_train),), generator=gen)
        opt.zero_grad(set_to_none=True)
        loss = _kl_batch(h_train[idx].to(dev), fin_train[idx].to(dev), head, W=W, b=b)
        loss.backward()
        opt.step()
        sched.step()
    kl_tuned = eval_kl(W.detach(), b.detach())
    A_mat = (torch.eye(d, dtype=torch.float32, device=dev) + W.detach()).cpu()
    b_vec = b.detach().cpu()
    return {"A": A_mat, "b": b_vec, "val_kl_logit": kl_logit, "val_kl_tuned": kl_tuned,
            "kl_reduction": kl_logit - kl_tuned, "rel_reduction": (kl_logit - kl_tuned) / max(kl_logit, 1e-12)}


def run_fit(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    if not ctx.model_config:
        raise RunContractError("fit-tuned-lens requires --model configs/models/<model>.yaml")
    name = ctx.model_config["name"]
    fcfg = cfg["fit"]
    layers = [int(x) for x in fcfg["layers"][name]]
    n_train = int(fcfg["n_train_prompts"]) if ctx.limit is None else max(2, ctx.limit)
    n_val = int(fcfg["n_val_prompts"]) if ctx.limit is None else max(1, ctx.limit // 2)
    seq_len = int(fcfg["seq_len"])
    seed = int(cfg["seed"])

    t0 = time.perf_counter()
    handle = load_model(ctx.model_config, device=ctx.device)
    seqs = _sample_wikitext_sequences(handle.tokenizer, dataset=fcfg["dataset"], config=fcfg["dataset_config"],
                                      split=fcfg["split"], n_total=n_train + n_val, seq_len=seq_len, seed=seed)
    tr_h, tr_fin = collect_residuals(handle, seqs[:n_train], layers)
    va_h, va_fin = collect_residuals(handle, seqs[n_train:], layers)

    J_map: dict[int, torch.Tensor] = {}
    b_map: dict[int, torch.Tensor] = {}
    metrics: dict[str, Any] = {}
    for l in layers:
        res = fit_layer_translator(
            tr_h[l], tr_fin, va_h[l], va_fin, handle.head,
            steps=int(fcfg["steps"]), batch_tokens=int(fcfg["batch_tokens"]),
            lr=float(fcfg["lr"]), weight_decay=float(fcfg["weight_decay"]),
            device=ctx.device, seed=seed + l,
        )
        if not (math.isfinite(res["val_kl_tuned"]) and res["val_kl_tuned"] < res["val_kl_logit"]):
            raise EngineeringFailed("kl_reduction", f"{name} layer {l}: tuned KL {res['val_kl_tuned']:.4f} did not beat logit KL {res['val_kl_logit']:.4f}")
        J_map[l] = res["A"].to(torch.float16)
        b_map[l] = res["b"].to(torch.float16)
        metrics[str(l)] = {k: v for k, v in res.items() if k not in ("A", "b")}
    del handle
    S2._free()

    out_pt = ctx.run.file("translators.pt")
    torch.save({"J": J_map, "b": b_map, "d_model": int(next(iter(J_map.values())).shape[0]),
                "n_prompts": n_train, "model": name, "metrics": metrics}, out_pt)
    ctx.run._note("translators.pt")
    elapsed = time.perf_counter() - t0
    report = {"stage": "fit-tuned-lens", "model": name, "layers": layers,
              "n_train_prompts": n_train, "n_val_prompts": n_val, "seq_len": seq_len, "seconds": elapsed,
              "translators_sha256": sha256_file(out_pt), "metrics": metrics}
    lines = [
        "## What ran", "",
        f"tuned-lens (`README.md`): fitted Tuned Lens translators on `{name}` at layers {layers} "
        f"({n_train} train + {n_val} val Wikitext-103 sequences of {seq_len} tokens, {elapsed:.1f}s).", "",
        "| Layer | Val KL (logit lens) | Val KL (tuned lens) | Reduction | Relative |",
        "|---:|---:|---:|---:|---:|",
    ]
    for l in layers:
        m = metrics[str(l)]
        lines.append(f"| {l} | {m['val_kl_logit']:.4f} | {m['val_kl_tuned']:.4f} | {m['kl_reduction']:.4f} | {m['rel_reduction']:.1%} |")
    lines += ["", "## Next step", "", f"Run `tuned-lens --phase dev` with `{out_pt.as_posix()}`."]
    return Outcome(status="PASS", summary="\n".join(lines) + "\n", report=report, send_back=["report.json"])


# --------------------------------------------------------------------------
# Step 2: Evaluate TL-OUT across all eligible cells (dev freeze + test)
# --------------------------------------------------------------------------


def _lens_scores(pr: Prompt, h_final: torch.Tensor, handle, A_mat: torch.Tensor | None) -> dict[int, float]:
    """Linearized lens score sum_p da_i(p) * (s . d_i) with s = A^T N^T W_U^T g (A=None is LL-OUT)."""
    hf = h_final.to(handle.device)
    w = output_direction(hf, handle.head, pr.t.answers)
    s = L.lens_sensitivity(w, hf, handle.head, A_mat)
    dir_scores = L.direction_scores(pr.W, s)
    da_sum = pr.da.float().sum(dim=0).to(dir_scores.device)
    vals = (da_sum * dir_scores).detach().cpu().tolist()
    return {f: float(v) for f, v in zip(pr.pool, vals)}


def _measure_tl(ctx: RunContext, cfg: dict[str, Any], parents: list[dict[str, Any]], tl_lens: L.JLens) -> dict[str, Any]:
    handle = load_model(parents[0]["frozen_protocol"]["model"], device=ctx.device)
    compare = list(cfg["compare_selectors"])
    ll_tol = float(cfg["ll_parity_max_abs_m1"])
    swap_bound = bool(cfg.get("parity_swap_bound", True))
    rows: dict[str, list[dict[str, Any]]] = {}
    raw: list[dict[str, Any]] = []
    cfgs, pks, provenance = {}, {}, {}
    ll_parity_max, seconds = 0.0, 0.0

    for p in parents:
        pf, key, data, prov = p["frozen_protocol"], p["key"], p["data"], p["prov"]
        model_cfg = pf["model"]
        provenance[key] = {"run": p["run_dir"].as_posix(), "parent_protocol_hash": pf["protocol_hash"], **prov}
        pcfg = pf.get("config_resolved") or S2._resolve(pf["config"])
        cfgs[key], pks[key] = pcfg, int(pf["primary_k"])
        s0 = ctx.load_upstream(Path(pf["stage0_run"]) / "stage0_decisions.json")
        causal = s0.get("causal_mode", s0["precision_mode"])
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
            A_mat = tl_lens.J(layer, device=ctx.device)
            u = s0["sae"][str(layer)]
            sae = A.load_sae_for(model_cfg, layer=layer, width=u["width"], l0=u["l0"], d_model=handle.d_model, suffix=u.get("suffix", ""),
                                 device=ctx.device, convention=u.get("convention"), repo_id=u.get("repo_id"), revision=u.get("revision"))
            at_cell = {(r["pair"], r["direction"], r["template"]): r for r in data["rows"] if _cell(r) == cell}
            todo = [r for r in at_cell.values() if r["full_gain"] >= floor]
            if ctx.limit is not None:
                keep = sorted({r["pair"] for r in todo})[: ctx.limit]
                todo = [r for r in todo if r["pair"] in keep]
            tl_cache: dict[str, dict[int, float]] = {}
            ll_cache: dict[str, dict[int, float]] = {}

            def prompt(t):
                return Prompt(handle, sae, cache, t, layer, site, causal=causal, strategy=strategy, batch_size=batch_size)

            def tl_of(pr: Prompt) -> dict[int, float]:
                if pr.t.key not in tl_cache:
                    tl_cache[pr.t.key] = _lens_scores(pr, cache.get(pr.t.source)["h_final"], handle, A_mat)
                return tl_cache[pr.t.key]

            def ll_of(pr: Prompt) -> dict[int, float]:
                if pr.t.key not in ll_cache:
                    ll_cache[pr.t.key] = _lens_scores(pr, cache.get(pr.t.source)["h_final"], handle, None)
                return ll_cache[pr.t.key]

            for r in sorted(todo, key=lambda x: x["trial"]):
                t0 = time.perf_counter()
                ev = prompt(trials[r["trial"]])
                effects = {int(f): v for f, v in r["effects"].items()}
                sup_rows = [at_cell[(r["pair"], r["direction"], tpl)] for tpl in r["support_templates"] if (r["pair"], r["direction"], tpl) in at_cell]
                sup = [prompt(trials[s["trial"]]) for s in sup_rows]
                ll_sup = S.support_scores(ll_of(x) for x in sup)
                ll_m1 = S.ranking_metrics(ll_sup, effects, ks=[])["M1"]
                stored_ll = r["metrics"]["LL-OUT"]["M1"]
                diff = 0.0 if ll_m1 is None and stored_ll is None else abs((ll_m1 or 0.0) - (stored_ll or 0.0))
                n_pool = len(effects)
                bound = max(ll_tol, 12.0 / (n_pool * (n_pool + 1))) if (swap_bound and n_pool > 1) else ll_tol
                ll_parity_max = max(ll_parity_max, diff)
                if diff > bound:
                    raise EngineeringFailed("parity", f"{key} {r['trial']} at {cell}: recomputed LL-OUT M1 {ll_m1:.6g}, stored {stored_ll:.6g} (bound {bound:.4g})")

                tl_sup = S.support_scores(tl_of(x) for x in sup)
                tl_in = tl_of(ev)
                universe = sorted(set().union(*[set(x.pool) for x in sup])) if sup else []
                selected = {str(k): S.select_top(tl_sup, k, universe) for k in ks}
                sets = {k: ev.eff(v) for k, v in selected.items()}
                wanted = sorted({e for e in sets.values() if e})
                res = dict(zip(wanted, ev.evaluate(wanted)))
                m_clean, m_full = r["m"]["clean"], r["m"]["FULL"]
                entries = {}
                for k, e in sets.items():
                    margin = res[e].margin if e else m_clean
                    entries[k] = {"selected": selected[k], "active": list(e), "margin": margin, "F": S.recovery(margin, m_clean, m_full),
                                  "norms": [res[e].intended_norm, res[e].realized_norm] if e else [0.0, 0.0]}
                tl = {"sets": entries, "M1": S.ranking_metrics(tl_sup, effects, ks=[])["M1"], "M1_in": S.ranking_metrics(tl_in, effects, ks=[])["M1"]}
                dt = time.perf_counter() - t0
                seconds += dt
                raw.append({"parent": key, "trial": r["trial"], "relation": r["relation"], "pair": r["pair"], "template": r["template"],
                            "direction": r["direction"], "layer": layer, "site": site, "full_gain": r["full_gain"], "tl_out": tl,
                            "ll_parity": diff, "seconds": dt})
                out.append(G.augmented(r, tl, compare, SIGNAL))
            del sae
            S2._free()
        rows[key] = out
    del handle
    S2._free()
    return {"rows": rows, "raw": raw, "cfgs": cfgs, "pks": pks, "provenance": provenance,
            "ll_parity_max": ll_parity_max, "seconds": seconds}


def _join_mid(rows: dict[str, list[dict[str, Any]]], stored: list[dict[str, Any]]) -> None:
    by_key = M._index(stored, "mid")
    for parent, sub in rows.items():
        for r in sub:
            mid = by_key.get((parent, r["trial"], _cell(r)))
            if mid is None:
                continue
            r["sets"]["MID"] = {k: {"F": v["F"]} for k, v in mid["sets"].items()}
            r["metrics"]["MID"] = mid["M1"]


def analyze_tl(rows: dict[str, list[dict[str, Any]]], cfgs: dict[str, dict[str, Any]], pks: dict[str, int], cfg: dict[str, Any], *,
               choices: dict[str, Any], seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {"family": {}, "toolkit": {}, "secondary": {}, "by_k": {}}
    names = [SIGNAL, "MID", *cfg["compare_selectors"]]
    for parent, sub in rows.items():
        pcfg, pk = cfgs[parent], pks[parent]
        floor, sesoi = pcfg["m2_min_full_gain"], pcfg["analysis"]["sesoi"]

        def test(value, *tag, margin=sesoi["M2"]):
            return family_test(sub, value, sesoi=margin, cfg=pcfg, seed=S2._hseed(seed, parent, *tag), sign=1)

        def m1_diff(a, b, cells=None):
            def get(r):
                if cells is not None and _cell(r) not in cells:
                    return None
                x, y = r["metrics"].get(a), r["metrics"].get(b)
                return None if x is None or y is None else x - y
            return get

        for a, b in (("JL-OUT", SIGNAL), (SIGNAL, "LL-OUT")):
            out["family"][f"{parent} | {a} - {b} (M1)"] = test(m1_diff(a, b), "M1", a, b, margin=sesoi["M1"])
            out["family"][f"{parent} | {a} - {b} (F at k = {pk})"] = test(M.f_diff(a, b, pk, floor), "F", a, b)
        out["family"][f"{parent} | MID - {SIGNAL} (F at k = {pk})"] = test(M.f_diff("MID", SIGNAL, pk, floor), "F", "MID", SIGNAL)
        out["toolkit"][f"{parent} | no-gradient toolkit with JL-OUT - without (F at k = {pk})"] = test(
            M.toolkit_diff(choices[parent]["no_gradient_tl"], pk, floor), "tk_tl")

        for cell in sorted({_cell(r) for r in sub}):
            for a, b in (("JL-OUT", SIGNAL), (SIGNAL, "LL-OUT")):
                out["secondary"][f"{parent} | {cell} | {a} - {b} (M1)"] = S2._strip(test(m1_diff(a, b, [cell]), "cM1", cell, a, b, margin=sesoi["M1"]))
                out["secondary"][f"{parent} | {cell} | {a} - {b} (F at k = {pk})"] = S2._strip(test(M.f_diff(a, b, pk, floor, [cell]), "cF", cell, a, b))
        per_k = {}
        for k in sorted({int(k) for r in sub for k in r["sets"][SIGNAL]}):
            per_k[str(k)] = {n: S2._pair_mean(sub, lambda r, n=n, k=k: S2._F_at(r, n, k) if r["full_gain"] >= floor else None) for n in names}
        out["by_k"][parent] = per_k

    kw = {"holm_alpha": float(cfg["holm_alpha"]), "margin_alpha": float(cfg["margin_alpha"]), "tost_alpha": float(cfg["tost_alpha"])}
    for fam in (out["family"], out["toolkit"]):
        correct_family(fam, **kw)
        for v in fam.values():
            if v:
                v["adjusted_verdict"] = M.adjusted_verdict(v)
    return S2._strip(out)


def run_eval(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    if ctx.phase not in ("dev", "test"):
        raise RunContractError("tuned-lens needs --phase dev or --phase test")
    if ctx.phase == "test" and json_hash(cfg) != json_hash(ctx.frozen["config"]):
        raise RunContractError("--config differs from the frozen protocol; a change needs an amendment")
    name, parents = G._parents(ctx)
    hashes = {p["key"]: p["frozen_protocol"]["protocol_hash"] for p in parents}
    if ctx.phase == "test" and ctx.frozen.get("parents") != hashes:
        raise RunContractError("the parents' protocols differ from the tuned-lens frozen protocol")
    tl_path = Path(cfg["translators"][name])
    a49_path = Path(cfg["a49_results"][name][ctx.phase])
    inputs = {tl_path.as_posix(): sha256_file(tl_path), a49_path.as_posix(): sha256_file(a49_path)}
    tl_lens = L.load_lens_file(str(tl_path))
    a49_rows = M._read(str(a49_path))

    m = _measure_tl(ctx, cfg, parents, tl_lens)
    rows, cfgs, pks = m["rows"], m["cfgs"], m["pks"]
    _join_mid(rows, a49_rows)
    write_results_zip(ctx.run.path, {"trials.jsonl": "".join(json.dumps(x, sort_keys=True, default=S2._jsonable) + "\n" for x in m["raw"])})

    if ctx.phase == "dev":
        choices = {key: {tier: S2.toolkit_choices(sub, cfgs[key], cfg["toolkits"][tier], pk=pks[key]) for tier in cfg["toolkits"]}
                   for key, sub in rows.items()}
    else:
        choices = ctx.frozen["toolkit_choices"]
    analysis = analyze_tl(rows, cfgs, pks, cfg, choices=choices, seed=int(cfg["seed"]))
    report = json.loads(json.dumps({
        "phase": ctx.phase, "model": name, "parents": m["provenance"], "inputs": inputs,
        "n_trials": len(m["raw"]), "ll_parity_max": m["ll_parity_max"], "toolkit_choices": choices,
        "seconds": m["seconds"], "analysis": analysis,
    }, default=S2._jsonable))
    summary = _summary_eval(report)
    if ctx.phase == "dev":
        protocol = {"stage": "tuned-lens", "smoke": ctx.smoke, "code_commit": ctx.git.get("commit"),
                    "source_run": ctx.run.path.as_posix(), "created_at": utc_now(), "config": cfg,
                    "model": parents[0]["frozen_protocol"]["model"], "parents": hashes, "inputs": inputs, "toolkit_choices": choices}
        frozen_protocol = seal_protocol(protocol)
        ctx.run.write_json("frozen_protocol.json", frozen_protocol)
        report["frozen_protocol_hash"] = frozen_protocol["protocol_hash"]
        return Outcome(status="FROZEN_AWAITING_APPROVAL", summary=summary, report=report, send_back=["frozen_protocol.json", "results.zip"])
    return Outcome(status="PASS", summary=summary, report=report, send_back=["results.zip"])


def _summary_eval(report: dict[str, Any]) -> str:
    a = report["analysis"]
    lines = [
        f"# Tuned Lens (`TL-OUT`), `{report['model']}`, {report['phase']}", "",
        f"{report['n_trials']} trial-cells, {report['seconds']:.0f}s, worst LL-OUT M1 parity {report['ll_parity_max']:.2e}.", "",
        "## Family (Holm across the checkpoint's contrasts)", "",
        "| Contrast | Estimate [95%] | Adjusted verdict |", "|---|---|---|",
    ]
    for k, v in a["family"].items():
        lines.append(f"| {k} | {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['adjusted_verdict']} |")
    lines += ["", "## Toolkit (`{NORM, LL-OUT, TL-OUT}` + `JL-OUT` minus without)", "",
              "| Contrast | Estimate [95%] | Adjusted verdict |", "|---|---|---|"]
    for k, v in a["toolkit"].items():
        lines.append(f"| {k} | {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['adjusted_verdict']} |")
    lines += ["", "## Per-cell secondary (`JL-OUT - TL-OUT` and `TL-OUT - LL-OUT`)", "",
              "| Cell contrast | Estimate [95%] |", "|---|---|"]
    for k, v in a["secondary"].items():
        lines.append(f"| {k} | {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] |")
    return "\n".join(lines) + "\n"
