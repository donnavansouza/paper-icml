"""Tests for tuned-lens (Tuned Lens fit and linearized TL-OUT scoring) and path-mechanism mechanism figure."""

from __future__ import annotations

import torch

from saeselect.analysis.figures import _pyplot, draw_mechanism, mechanism_data
from saeselect.lens import lens_sensitivity
from saeselect.readout import HeadSpec
from saeselect.stages.tuned_lens import fit_layer_translator


def test_fit_layer_translator_reduces_kl_and_identity_parity():
    torch.manual_seed(0)
    d, vocab = 16, 32
    W_U = torch.randn(vocab, d)
    gamma = torch.ones(d)
    head = HeadSpec(W_U=W_U, gamma=gamma, eps=1e-6, softcap=None, gain_form="weight")

    # Plant a clean linear map from layer l to final residual: h_fin = h_l @ A_true.T + b_true
    A_true = torch.eye(d) + 0.3 * torch.randn(d, d)
    b_true = 0.2 * torch.randn(d)
    h_tr = torch.randn(128, d)
    fin_tr = h_tr @ A_true.T + b_true
    h_va = torch.randn(64, d)
    fin_va = h_va @ A_true.T + b_true

    res = fit_layer_translator(
        h_tr, fin_tr, h_va, fin_va, head,
        steps=40, batch_tokens=64, lr=5e-2, weight_decay=0.0, device="cpu", seed=7,
    )
    assert res["val_kl_tuned"] < res["val_kl_logit"]
    assert res["A"].shape == (d, d)

    # Twin parity: A = I gives identical linearized sensitivity to J = None (LL-OUT)
    w = torch.randn(d)
    h_f = torch.randn(d)
    s_ll = lens_sensitivity(w, h_f, head, None)
    s_eye = lens_sensitivity(w, h_f, head, torch.eye(d))
    assert torch.allclose(s_ll, s_eye, atol=1e-6)


def test_mechanism_figure_draws():
    rep = {
        "summaries": {
            "m1": {
                "path_summary": {
                    "alphas": [0.0, 0.5, 1.0],
                    "mean_F": [0.0, 0.5, 1.0],
                    "mean_dir_deriv_norm": [0.02, 4.0, 0.05],
                    "median_alpha_zero": 0.50,
                    "median_s_curve_ratio": 100.0,
                }
            }
        }
    }
    d = mechanism_data(rep, {"m1": "Model 1"})
    plt = _pyplot()
    fig = draw_mechanism(plt, d)
    assert fig is not None
    plt.close("all")
