"""``python -m saeselect dev-diagnostics``: dev-diagnostics, development-selection diagnostics for the toolkit contrasts of integrated-gradients, midpoint and portable-edit (README.md).

    python -m saeselect dev-diagnostics --config configs/analysis/dev_diagnostics.yaml --out analysis/a51-01

Post hoc, CPU only. Reads the stored development and test archives of integrated-gradients, midpoint, portable-edit and their Stage 2 parents.
For every suite, toolkit tier, run, relation and cell:
  - verifies that recomputed development argmax choices match each test report's stored ``toolkit_choices``;
  - computes dev/test argmax agreement, dev-selection regret on test, and the gap ``JL-OUT - best(base)`` on dev and test.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from saeselect.analysis import rebuild as R
from saeselect.provenance import GateFailed, sha256_file
from saeselect.runner import Outcome, RunContext
from saeselect.stages import selection as S2
from saeselect.stages.equal_size import _cell


def _read_jsonl_zip(run_dir: Path) -> list[dict[str, Any]]:
    with zipfile.ZipFile(run_dir / "results.zip") as z:
        return [json.loads(line) for line in io.TextIOWrapper(z.open("trials.jsonl"), encoding="utf-8")]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pair_mean_and_count(rows: list[dict[str, Any]], fn) -> tuple[float | None, int]:
    by_pair: dict[str, list[float]] = {}
    for r in rows:
        v = fn(r)
        if v is not None and math.isfinite(v):
            by_pair.setdefault(r["pair"], []).append(float(v))
    if not by_pair:
        return None, 0
    return float(np.mean([float(np.mean(vs)) for vs in by_pair.values()])), len(by_pair)


def _argmax(means: dict[str, float | None], sels: list[str]) -> str:
    return max(sels, key=lambda n: (means[n] if means[n] is not None else -math.inf, -sels.index(n)))


def _join_parent_and_signal(parent_rows: list[dict[str, Any]], ext_rows: list[dict[str, Any]], *,
                            parent_key: str, signal_field: str, signal_name: str, pk: int, floor: float) -> list[dict[str, Any]]:
    """Joins parent rows (at or above ``floor``) with integrated-gradients/midpoint rows on (trial, cell), returning unified per-trial score dicts."""
    p_idx = {(r["trial"], _cell(r)): r for r in parent_rows if r["full_gain"] >= floor}
    out: list[dict[str, Any]] = []
    for er in ext_rows:
        if er["parent"] != parent_key:
            continue
        cell = _cell(er)
        pr = p_idx.get((er["trial"], cell))
        if pr is None:
            continue
        scores: dict[str, float | None] = {}
        for sel, per_k in pr["sets"].items():
            entry = per_k.get(str(pk))
            scores[sel] = None if entry is None else entry.get("F")
        sig_entry = (er.get(signal_field) or {}).get("sets", {}).get(str(pk))
        scores[signal_name] = None if sig_entry is None else sig_entry.get("F")
        out.append({"relation": er["relation"], "pair": er["pair"], "cell": cell, "scores": scores})
    return out


def _extract_portable(ext_rows: list[dict[str, Any]], *, parent_key: str, pk: int) -> list[dict[str, Any]]:
    """Extracts portable margin gains G = margin - m_clean per trial from portable-edit's trials.jsonl."""
    out: list[dict[str, Any]] = []
    for er in ext_rows:
        if er["parent"] != parent_key:
            continue
        m_clean = float(er["m_clean"])
        scores: dict[str, float | None] = {}
        for sel, per_k in er["portable"].items():
            entry = per_k.get(str(pk))
            scores[sel] = None if entry is None else float(entry["margin"]) - m_clean
        out.append({"relation": er["relation"], "pair": er["pair"], "cell": _cell(er), "scores": scores})
    return out


def _quantiles(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"min": None, "q25": None, "median": None, "q75": None, "max": None, "mean": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "min": float(np.min(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "median": float(np.median(arr)),
        "q75": float(np.quantile(arr, 0.75)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def _aggregate(cells: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(cells)
    if not n:
        return {"n_relation_cells": 0}
    regret_base = [c["dev_regret_base"] for c in cells if c["dev_regret_base"] is not None]
    regret_with = [c["dev_regret_with_jl"] for c in cells if c["dev_regret_with_jl"] is not None]
    gap_dev = [c["jl_gap_to_best_dev"] for c in cells if c["jl_gap_to_best_dev"] is not None]
    gap_test = [c["jl_gap_to_best_test"] for c in cells if c["jl_gap_to_best_test"] is not None]
    oracle_gain = [c["jl_oracle_gain_on_test"] for c in cells if c["jl_oracle_gain_on_test"] is not None]
    return {
        "n_relation_cells": n,
        "jl_chosen_on_dev": sum(c["dev_argmax_with_jl"] == "JL-OUT" for c in cells),
        "jl_chosen_on_test": sum(c["test_argmax_with_jl"] == "JL-OUT" for c in cells),
        "dev_eq_test_base_count": sum(c["dev_eq_test_base"] for c in cells),
        "dev_eq_test_base_rate": sum(c["dev_eq_test_base"] for c in cells) / n,
        "dev_eq_test_with_jl_count": sum(c["dev_eq_test_with_jl"] for c in cells),
        "dev_eq_test_with_jl_rate": sum(c["dev_eq_test_with_jl"] for c in cells) / n,
        "dev_regret_base": _quantiles(regret_base),
        "dev_regret_with_jl": _quantiles(regret_with),
        "jl_gap_to_best_dev": _quantiles(gap_dev),
        "jl_gap_to_best_test": _quantiles(gap_test),
        "jl_beats_base_on_test_count": sum(c["jl_beats_base_on_test"] for c in cells),
        "jl_beats_base_by_margin_on_test_count": sum(c["jl_beats_base_by_margin_on_test"] for c in cells),
        "jl_oracle_gain_on_test": _quantiles(oracle_gain),
    }


def diagnose_toolkit(dev_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]], *,
                     base: list[str], with_jl: list[str], margin: float,
                     stored_choices: dict[str, dict[str, Any]] | None = None,
                     label: str = "") -> tuple[list[dict[str, Any]], list[str]]:
    """Computes per-(relation, cell) diagnostics and checks stored dev choices against recomputed ones."""
    names = list(dict.fromkeys([*base, *with_jl]))
    keys = sorted({(r["relation"], r["cell"]) for r in dev_rows} | {(r["relation"], r["cell"]) for r in test_rows})
    cells: list[dict[str, Any]] = []
    mismatches: list[str] = []
    for rel, cell in keys:
        dsub = [r for r in dev_rows if r["relation"] == rel and r["cell"] == cell]
        tsub = [r for r in test_rows if r["relation"] == rel and r["cell"] == cell]
        if not dsub or not tsub:
            continue
        dev_means: dict[str, float | None] = {}
        test_means: dict[str, float | None] = {}
        n_dev, n_test = 0, 0
        for n in names:
            dm, nd = _pair_mean_and_count(dsub, lambda r, n=n: r["scores"].get(n))
            tm, nt = _pair_mean_and_count(tsub, lambda r, n=n: r["scores"].get(n))
            dev_means[n], test_means[n] = dm, tm
            n_dev, n_test = max(n_dev, nd), max(n_test, nt)
        dev_base = _argmax(dev_means, base)
        dev_with = _argmax(dev_means, with_jl)
        test_base = _argmax(test_means, base)
        test_with = _argmax(test_means, with_jl)
        if stored_choices is not None:
            sc = (stored_choices.get(rel) or {}).get(cell)
            if not sc or sc.get("base") != dev_base or sc.get("with_jl") != dev_with:
                mismatches.append(f"{label} {rel} {cell}: stored {None if not sc else (sc.get('base'), sc.get('with_jl'))}, "
                                  f"recomputed {(dev_base, dev_with)}")
        t_dev_base = test_means[dev_base]
        t_dev_with = test_means[dev_with]
        t_test_base = test_means[test_base]
        t_test_with = test_means[test_with]
        d_jl, d_best_base = dev_means.get("JL-OUT"), dev_means[dev_base]
        t_jl, t_best_base = test_means.get("JL-OUT"), t_test_base
        gap_dev = None if d_jl is None or d_best_base is None else d_jl - d_best_base
        gap_test = None if t_jl is None or t_best_base is None else t_jl - t_best_base
        regret_base = None if t_test_base is None or t_dev_base is None else t_test_base - t_dev_base
        regret_with = None if t_test_with is None or t_dev_with is None else t_test_with - t_dev_with
        oracle_gain = None if t_jl is None or t_dev_base is None else max(0.0, t_jl - t_dev_base)
        cells.append({
            "relation": rel,
            "cell": cell,
            "n_dev_pairs": n_dev,
            "n_test_pairs": n_test,
            "margin": margin,
            "dev_means": dev_means,
            "test_means": test_means,
            "dev_argmax_base": dev_base,
            "dev_argmax_with_jl": dev_with,
            "test_argmax_base": test_base,
            "test_argmax_with_jl": test_with,
            "dev_eq_test_base": dev_base == test_base,
            "dev_eq_test_with_jl": dev_with == test_with,
            "dev_regret_base": regret_base,
            "dev_regret_with_jl": regret_with,
            "jl_gap_to_best_dev": gap_dev,
            "jl_gap_to_best_test": gap_test,
            "jl_beats_base_on_test": bool(gap_test is not None and gap_test > 0.0),
            "jl_beats_base_by_margin_on_test": bool(gap_test is not None and gap_test > margin),
            "jl_oracle_gain_on_test": oracle_gain,
        })
    return cells, mismatches


def run(ctx: RunContext) -> Outcome:
    cfg = ctx.config
    parents_cfg: dict[str, dict[str, Any]] = cfg["parents"]
    # Load parent metadata (pk, floor, sesoi) and cache parent rows on demand.
    pmeta: dict[str, dict[str, Any]] = {}
    for pkey, pentry in parents_cfg.items():
        pf = _read_json(Path(pentry["frozen"]))
        pcfg = pf.get("config_resolved") or S2._resolve(pf["config"])
        pmeta[pkey] = {
            "checkpoint": pentry["checkpoint"],
            "pk": int(pf["primary_k"]),
            "floor": float(pcfg["m2_min_full_gain"]),
            "sesoi_m2": float(pcfg["analysis"]["sesoi"]["M2"]),
            "dev_run": Path(pentry["dev_run"]),
            "test_run": Path(pentry["test_run"]),
            "protocol_hash": pf["protocol_hash"],
        }

    parent_rows_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def get_parent_rows(pkey: str, phase: str) -> list[dict[str, Any]]:
        k = (pkey, phase)
        if k not in parent_rows_cache:
            run_dir = pmeta[pkey]["dev_run"] if phase == "dev" else pmeta[pkey]["test_run"]
            parent_rows_cache[k] = R.read_run(run_dir)["rows"]
        return parent_rows_cache[k]

    report: dict[str, Any] = {"suites": {}, "provenance": {}}
    mismatches: list[str] = []

    for sname, scfg in cfg["suites"].items():
        endpoint = scfg["endpoint"]
        suite_out: dict[str, Any] = {"endpoint": endpoint, "tiers": {}}
        prov_suite: dict[str, Any] = {}
        ext_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
        rep_cache: dict[str, dict[str, Any]] = {}
        for ckpt, rpair in scfg["runs"].items():
            dpath, tpath = Path(rpair["dev"]), Path(rpair["test"])
            ext_cache[(ckpt, "dev")] = _read_jsonl_zip(dpath)
            ext_cache[(ckpt, "test")] = _read_jsonl_zip(tpath)
            rep_cache[ckpt] = _read_json(tpath / "report.json")
            prov_suite[ckpt] = {
                "dev_zip_sha256": sha256_file(dpath / "results.zip"),
                "test_zip_sha256": sha256_file(tpath / "results.zip"),
                "test_report_sha256": sha256_file(tpath / "report.json"),
            }
        report["provenance"][sname] = prov_suite

        for tier, tcfg in scfg["toolkits"].items():
            base, with_jl = list(tcfg["base"]), list(tcfg["with_jl"])
            by_run: dict[str, Any] = {}
            all_cells: list[dict[str, Any]] = []
            for pkey, pm in pmeta.items():
                ckpt = pm["checkpoint"]
                pk, floor = pm["pk"], pm["floor"]
                test_rep = rep_cache[ckpt]
                if endpoint == "F":
                    drows = _join_parent_and_signal(
                        get_parent_rows(pkey, "dev"), ext_cache[(ckpt, "dev")],
                        parent_key=pkey, signal_field=scfg["signal_field"], signal_name=scfg["signal_name"], pk=pk, floor=floor,
                    )
                    trows = _join_parent_and_signal(
                        get_parent_rows(pkey, "test"), ext_cache[(ckpt, "test")],
                        parent_key=pkey, signal_field=scfg["signal_field"], signal_name=scfg["signal_name"], pk=pk, floor=floor,
                    )
                    margin = pm["sesoi_m2"]
                else:
                    drows = _extract_portable(ext_cache[(ckpt, "dev")], parent_key=pkey, pk=pk)
                    trows = _extract_portable(ext_cache[(ckpt, "test")], parent_key=pkey, pk=pk)
                    margin = float(test_rep["margin_gain_sesoi"][pkey])
                tc_parent = test_rep["toolkit_choices"][pkey]
                stored = tc_parent if sname == "a47" else tc_parent[tier]
                cells, mis = diagnose_toolkit(
                    drows, trows, base=base, with_jl=with_jl, margin=margin,
                    stored_choices=stored, label=f"{sname}/{tier}/{pkey}",
                )
                mismatches.extend(mis)
                for c in cells:
                    all_cells.append({"run": pkey, **c})
                by_run[pkey] = {"primary_k": pk, "margin": margin, "summary": _aggregate(cells), "cells": cells}
            suite_out["tiers"][tier] = {"base": base, "with_jl": with_jl, "overall": _aggregate(all_cells), "runs": by_run}
        report["suites"][sname] = suite_out

    if mismatches:
        raise GateFailed("reproduction", f"{len(mismatches)} dev toolkit choices differ from stored test reports",
                         mismatches[:20], report={"mismatches": mismatches})
    return Outcome(status="PASS", summary=_summary(report), report=report, send_back=[])


def _fmt(v: float | None, digits: int = 3) -> str:
    return "n/a" if v is None else f"{v:+.{digits}f}" if digits > 0 else f"{v:.0f}"


def _summary(report: dict[str, Any]) -> str:
    lines = [
        "## What ran",
        "",
        "dev-diagnostics (`README.md`), post hoc (CPU): development-selection diagnostics for the toolkit contrasts of integrated-gradients, midpoint and portable-edit.",
        "Every recomputed development choice matched the frozen `toolkit_choices` in the stored test reports (0 mismatches).",
        "",
    ]
    for sname, s in report["suites"].items():
        ep = s["endpoint"]
        lines += [f"## Suite {sname.upper()} (endpoint {ep})", ""]
        lines += [
            "| Tier | Relation-cells | JL chosen (dev / test) | Dev=Test (base / with JL) | Mean regret (base / with JL) | Median JL − best(base) test [min, max] | JL > base on test (any / > margin) |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
        for tier, t in s["tiers"].items():
            ov = t["overall"]
            n = ov["n_relation_cells"]
            gt = ov["jl_gap_to_best_test"]
            rb, rw = ov["dev_regret_base"], ov["dev_regret_with_jl"]
            lines.append(
                f"| {tier} | {n} | {ov['jl_chosen_on_dev']} / {ov['jl_chosen_on_test']} | "
                f"{ov['dev_eq_test_base_count']}/{n} ({ov['dev_eq_test_base_rate']:.0%}) / "
                f"{ov['dev_eq_test_with_jl_count']}/{n} ({ov['dev_eq_test_with_jl_rate']:.0%}) | "
                f"{rb['mean']:.4f} / {rw['mean']:.4f} | "
                f"{_fmt(gt['median'])} [{_fmt(gt['min'])}, {_fmt(gt['max'])}] | "
                f"{ov['jl_beats_base_on_test_count']} / {ov['jl_beats_base_by_margin_on_test_count']} |"
            )
        lines.append("")
        for tier, t in s["tiers"].items():
            lines += [f"### {sname.upper()} — {tier} per run", "",
                      "| Run | k | Margin | Cells | JL (dev/test) | Dev=Test (with JL) | Mean regret (with JL) | Median JL − best(base) test | JL > base (any / > margin) |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for pkey, r in t["runs"].items():
                sm = r["summary"]
                nc = sm["n_relation_cells"]
                lines.append(
                    f"| {pkey} | {r['primary_k']} | {r['margin']:.2f} | {nc} | "
                    f"{sm['jl_chosen_on_dev']}/{sm['jl_chosen_on_test']} | "
                    f"{sm['dev_eq_test_with_jl_count']}/{nc} | "
                    f"{sm['dev_regret_with_jl']['mean']:.4f} | "
                    f"{_fmt(sm['jl_gap_to_best_test']['median'])} | "
                    f"{sm['jl_beats_base_on_test_count']} / {sm['jl_beats_base_by_margin_on_test_count']} |"
                )
            lines.append("")
    lines += ["## Next step", "", "Send back `analysis/a51-01` via `scripts/sendback.sh`."]
    return "\n".join(lines) + "\n"
