"""Tests für das DC+ELO-Ensemble (Produktionsmodell) + Markt-Anker."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.match_predictor import EloGoalModel
from src.models.blend import (BlendedModel, BlendedPredictor,
                              MarketAnchoredModel, tilt_matrix_to_probs)
from src.models.dixon_coles import DixonColesModel


def _dc(teams, home_adv=0.3, rho=-0.05) -> DixonColesModel:
    return DixonColesModel(
        teams=teams,
        attack={t: 0.1 * i for i, t in enumerate(teams)},
        defense={t: 0.05 * i for i, t in enumerate(teams)},
        home_adv=home_adv, rho=rho, mean_attack=0.0, mean_defense=0.0,
    )


def _blend(teams, w_dc=0.5, T=1.05) -> BlendedModel:
    elo = {t: 1500.0 + 100.0 * i for i, t in enumerate(teams)}
    return BlendedModel(dc=_dc(teams), elo_ratings=elo, goal_model=EloGoalModel(),
                        w_dc=w_dc, temperature=T)


# --------------------------------------------------------------------------- #
# Tilting
# --------------------------------------------------------------------------- #
def test_tilt_hits_target_exactly():
    model = _blend(["A", "B"])
    mat = model.dc.score_matrix("A", "B")
    target = np.array([0.5, 0.3, 0.2])
    out = tilt_matrix_to_probs(mat, target)
    assert out.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.tril(out, -1).sum() == pytest.approx(0.5, abs=1e-12)
    assert np.trace(out) == pytest.approx(0.3, abs=1e-12)
    assert np.triu(out, 1).sum() == pytest.approx(0.2, abs=1e-12)


def test_tilt_preserves_conditional_score_distribution():
    model = _blend(["A", "B"])
    mat = model.dc.score_matrix("A", "B")
    out = tilt_matrix_to_probs(mat, np.array([0.6, 0.25, 0.15]))
    # Innerhalb der Heimsieg-Region bleiben die Verhältnisse erhalten.
    il = np.tril_indices(mat.shape[0], -1)
    ratio = out[il] / mat[il]
    assert np.allclose(ratio, ratio[0])


# --------------------------------------------------------------------------- #
# BlendedModel
# --------------------------------------------------------------------------- #
def test_blend_matrix_normalised_and_probs_consistent():
    model = _blend(["A", "B"])
    mat = model.score_matrix("A", "B", neutral=True)
    assert mat.sum() == pytest.approx(1.0, abs=1e-9)
    pr = model.outcome_probs("A", "B", neutral=True)
    assert sum(pr.values()) == pytest.approx(1.0, abs=1e-9)


def test_blend_w1_T1_equals_pure_dc():
    model = _blend(["A", "B"], w_dc=1.0, T=1.0)
    mat = model.score_matrix("A", "B", neutral=True)
    assert np.allclose(mat, model.dc.score_matrix("A", "B", neutral=True), atol=1e-12)


def test_blend_rates_positive_and_ordered():
    # Team B ist stärker (höherer Angriff + besseres ELO) → mehr erwartete Tore.
    model = _blend(["A", "B"])
    lam_a, lam_b = model.rates("A", "B", neutral=True)
    assert lam_a > 0 and lam_b > 0
    assert lam_b > lam_a


# --------------------------------------------------------------------------- #
# BlendedPredictor (Simulation)
# --------------------------------------------------------------------------- #
def test_predictor_sample_goals_matches_matrix_distribution():
    model = _blend(["A", "B"])
    pred = BlendedPredictor(model=model)
    rng = np.random.default_rng(0)
    mat = model.score_matrix("A", "B", neutral=True)
    n = 20_000
    draws = sum(1 for _ in range(n)
                if (lambda g: g[0] == g[1])(pred.sample_goals("A", "B", rng)))
    p_draw = float(np.trace(mat))
    assert draws / n == pytest.approx(p_draw, abs=0.02)


def test_predictor_host_advantage_only_for_hosts():
    model = _blend(["Host", "Guest"])
    pred = BlendedPredictor(model=model, host_teams=frozenset({"Host"}))
    lam_neutral = pred("Host", "Guest", neutral=True)
    lam_home = pred("Host", "Guest", neutral=False)
    assert lam_home[0] > lam_neutral[0]
    pred2 = BlendedPredictor(model=model, host_teams=frozenset())
    assert pred2("Host", "Guest", neutral=False) == pred2("Host", "Guest", neutral=True)


# --------------------------------------------------------------------------- #
# MarketAnchoredModel
# --------------------------------------------------------------------------- #
def _anchored(teams, market, w=0.85) -> MarketAnchoredModel:
    return MarketAnchoredModel(base=_blend(teams), market=market, w_market=w)


def test_market_anchor_hits_blended_target():
    base = _blend(["A", "B"])
    mkt_probs = np.array([0.7, 0.2, 0.1])
    model = MarketAnchoredModel(
        base=base, market={("A", "B"): {"probs": mkt_probs, "total_line": None,
                                        "p_over": None}}, w_market=0.85)
    raw_mat = base.score_matrix("A", "B", neutral=True)
    raw = np.array([np.tril(raw_mat, -1).sum(), np.trace(raw_mat), np.triu(raw_mat, 1).sum()])
    target = 0.15 * raw + 0.85 * mkt_probs
    pr = model.outcome_probs("A", "B", neutral=True)
    assert np.allclose([pr["home"], pr["draw"], pr["away"]], target, atol=1e-9)


def test_market_anchor_reversed_orientation_flips():
    market = {("A", "B"): {"probs": np.array([0.7, 0.2, 0.1]),
                           "total_line": None, "p_over": None}}
    model = _anchored(["A", "B"], market, w=1.0)
    pr_fwd = model.outcome_probs("A", "B", neutral=True)
    pr_rev = model.outcome_probs("B", "A", neutral=True)
    assert pr_rev["away"] == pytest.approx(pr_fwd["home"], abs=1e-9)
    assert pr_rev["home"] == pytest.approx(pr_fwd["away"], abs=1e-9)


def test_market_anchor_total_line_moves_goal_sum():
    market = {("A", "B"): {"probs": np.array([0.4, 0.3, 0.3]),
                           "total_line": 2.5, "p_over": 0.80}}
    model = _anchored(["A", "B"], market, w=1.0)
    mat = model.score_matrix("A", "B", neutral=True)
    gx = np.arange(mat.shape[0])
    over = (gx[:, None] + gx[None, :]) > 2.5
    assert float(mat[over].sum()) == pytest.approx(0.80, abs=0.01)
    pr = model.outcome_probs("A", "B", neutral=True)
    assert pr["home"] == pytest.approx(0.4, abs=1e-6)  # 1X2 bleibt exakt


def test_match_without_odds_falls_back_to_base():
    model = _anchored(["A", "B"], market={})
    base_mat = model.base.score_matrix("A", "B", neutral=True)
    assert np.allclose(model.score_matrix("A", "B", neutral=True), base_mat, atol=1e-12)
