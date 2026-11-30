"""Tests for unified path and non-additive remainder mechanism diagnostic."""

from __future__ import annotations

import pytest

from saeselect.stages.mechanism import _interp_1d, _r2_identity, _r2_linear, _zero_crossing, summarize_target


def test_path_helpers():
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    margins = [-4.0, -3.0, 1.0, 3.5, 4.0]
    az = _zero_crossing(alphas, margins)
    assert az == pytest.approx(0.25 + 0.25 * (3.0 / 4.0))
    assert _interp_1d(alphas, [0.0, 0.1, 0.5, 0.9, 1.0], 0.375) == pytest.approx(0.3)
    assert _r2_linear([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(1.0)
    assert _r2_identity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_summarize_target():
    def _sel(f, u, rho, proj, fpred):
        return {
            "F": f, "U": u, "N": f - u, "rho": rho, "cos_full": 0.7, "proj_full": proj,
            "orth_norm_ratio": 0.2, "coherence": 1.2, "dot_grad_src": 0.1, "dot_grad_mid": proj,
            "dot_grad_ig": proj, "f_pred_scurve": fpred, "n_pred_scurve": fpred - u,
            "F_curve": {"0.25": f * 0.1, "0.50": f * 0.3, "0.75": f * 0.7, "1.00": f},
        }

    rows = [
        {
            "full_gain": 10.0,
            "path": {
                "alphas": [0.0, 0.5, 1.0], "m": [-5.0, 0.5, 5.0], "F": [0.0, 0.55, 1.0],
                "grad_norm": [1.0, 5.0, 1.0], "dir_deriv": [1.0, 20.0, 1.0],
                "alpha_zero": 0.45, "alpha_peak_deriv": 0.5, "s_curve_ratio": 20.0,
            },
            "selectors": {
                "ATP": _sel(0.20, 0.15, 0.40, 0.20, 0.22),
                "JL-OUT": _sel(0.45, 0.08, 0.45, 0.45, 0.48),
                "MID": _sel(0.75, 0.10, 0.50, 0.70, 0.74),
                "IG": _sel(0.78, 0.10, 0.50, 0.72, 0.76),
            },
        },
        {
            "full_gain": 12.0,
            "path": {
                "alphas": [0.0, 0.5, 1.0], "m": [-6.0, 0.0, 6.0], "F": [0.0, 0.50, 1.0],
                "grad_norm": [1.0, 4.0, 1.0], "dir_deriv": [2.0, 18.0, 2.0],
                "alpha_zero": 0.50, "alpha_peak_deriv": 0.5, "s_curve_ratio": 9.0,
            },
            "selectors": {
                "ATP": _sel(0.25, 0.18, 0.42, 0.25, 0.26),
                "JL-OUT": _sel(0.50, 0.10, 0.46, 0.48, 0.51),
                "MID": _sel(0.80, 0.12, 0.52, 0.75, 0.79),
                "IG": _sel(0.82, 0.12, 0.52, 0.76, 0.80),
            },
        },
    ]
    s = summarize_target(rows, ["ATP", "JL-OUT", "MID", "IG"])
    assert s["path_summary"]["median_alpha_zero"] == pytest.approx(0.475)
    assert s["explain_N"]["n_pred_scurve"]["r2_identity"] > 0.95
    assert s["within_trial_spearman_N"]["n_pred_scurve"] == pytest.approx(1.0)
