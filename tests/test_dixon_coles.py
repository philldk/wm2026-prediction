"""Tests für das Dixon-Coles-Modell (Schritt E)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import dixon_coles as dc
from src.models.dixon_coles import (
    DixonColesModel,
    DixonColesPredictor,
    fit_dixon_coles,
    tau,
)


# --------------------------------------------------------------------------- #
# τ-Korrektur
# --------------------------------------------------------------------------- #
def test_tau_only_low_scores_corrected():
    x = np.array([0, 0, 1, 1, 2, 3])
    y = np.array([0, 1, 0, 1, 2, 0])
    lam = np.full(6, 1.4); mu = np.full(6, 1.1); rho = -0.05
    t = tau(x, y, lam, mu, rho)
    assert t[0] == pytest.approx(1.0 - 1.4 * 1.1 * rho)
    assert t[1] == pytest.approx(1.0 + 1.4 * rho)
    assert t[2] == pytest.approx(1.0 + 1.1 * rho)
    assert t[3] == pytest.approx(1.0 - rho)
    assert t[4] == pytest.approx(1.0)  # (2,2) unkorrigiert
    assert t[5] == pytest.approx(1.0)  # (3,0) unkorrigiert


# --------------------------------------------------------------------------- #
# Analytischer Gradient
# --------------------------------------------------------------------------- #
def _toy_matches(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(6)]
    base = pd.Timestamp("2020-01-01")
    rows = []
    for k in range(n):
        i, j = rng.choice(6, 2, replace=False)
        rows.append({
            "date": base + pd.Timedelta(days=int(k)),
            "home_team": teams[i], "away_team": teams[j],
            "home_score": int(rng.poisson(1.5)), "away_score": int(rng.poisson(1.1)),
            "neutral": bool(k % 3 == 0),
        })
    return pd.DataFrame(rows)


def test_analytic_gradient_matches_finite_difference():
    m = _toy_matches()
    d = dc._prepare(m, half_life_days=365, ref_date=m["date"].max())
    n = len(d.teams)
    rng = np.random.default_rng(1)
    p = rng.normal(0, 0.3, 2 * n + 2); p[-2] = 0.2; p[-1] = -0.03
    _, g = dc._nll_and_grad(p, d)
    eps = 1e-6
    gnum = np.zeros_like(p)
    for k in range(len(p)):
        pp = p.copy(); pp[k] += eps
        pm = p.copy(); pm[k] -= eps
        gnum[k] = (dc._nll_and_grad(pp, d)[0] - dc._nll_and_grad(pm, d)[0]) / (2 * eps)
    assert np.max(np.abs(g - gnum)) < 1e-5


# --------------------------------------------------------------------------- #
# Fit & Vorhersage
# --------------------------------------------------------------------------- #
def test_fit_recovers_relative_strength():
    # Strong schlägt Mid, Mid schlägt Weak (verbundener Graph) → Stärke-Ordnung lernbar.
    base = pd.Timestamp("2021-01-01")
    rows = []
    for k in range(40):
        rows.append({"date": base + pd.Timedelta(days=k), "home_team": "Strong",
                     "away_team": "Mid", "home_score": 3, "away_score": 0, "neutral": True})
        rows.append({"date": base + pd.Timedelta(days=k), "home_team": "Mid",
                     "away_team": "Weak", "home_score": 2, "away_score": 0, "neutral": True})
        rows.append({"date": base + pd.Timedelta(days=k), "home_team": "Strong",
                     "away_team": "Weak", "home_score": 4, "away_score": 0, "neutral": True})
    model = fit_dixon_coles(pd.DataFrame(rows), half_life_days=3650, min_matches=2)
    # Stärke = Angriff + Abwehr (defense ist so orientiert, dass höher = besser).
    strength = lambda t: model.attack[t] + model.defense[t]
    assert strength("Strong") > strength("Mid") > strength("Weak")


def test_probabilities_normalised():
    model = fit_dixon_coles(_toy_matches(), half_life_days=365, min_matches=2)
    pr = model.outcome_probs("T0", "T1", neutral=True)
    assert sum(pr.values()) == pytest.approx(1.0, abs=1e-6)
    assert model.score_matrix("T0", "T1").sum() == pytest.approx(1.0, abs=1e-6)


def test_rates_unknown_team_uses_mean_no_crash():
    model = fit_dixon_coles(_toy_matches(), half_life_days=365, min_matches=2)
    lam_h, lam_a = model.rates("T0", "Unknown Nation", neutral=True)
    assert lam_h > 0 and lam_a > 0


# --------------------------------------------------------------------------- #
# Match-Importance-Gewichtung
# --------------------------------------------------------------------------- #
def test_importance_weights_tiers():
    df = pd.DataFrame({"tournament": ["Friendly", "FIFA Series", "FIFA World Cup",
                                      "FIFA World Cup qualification", "UEFA Euro"]})
    w = dc.importance_weights(df, friendly_weight=0.5, tier1_boost=2.0)
    assert list(w) == [0.5, 0.5, 2.0, 1.0, 2.0]


def test_importance_weights_without_tournament_column():
    df = pd.DataFrame({"home_team": ["A"], "away_team": ["B"]})
    assert list(dc.importance_weights(df, 0.5, 2.0)) == [1.0]


def test_neutral_importance_weights_reproduce_unweighted_fit():
    m = _toy_matches()
    m["tournament"] = ["Friendly" if k % 2 == 0 else "FIFA World Cup" for k in range(len(m))]
    a = fit_dixon_coles(m, half_life_days=365, min_matches=2,
                        friendly_weight=1.0, tier1_boost=1.0)
    b = fit_dixon_coles(m.drop(columns=["tournament"]), half_life_days=365, min_matches=2)
    assert a.attack["T0"] == pytest.approx(b.attack["T0"], abs=1e-6)
    assert a.rho == pytest.approx(b.rho, abs=1e-6)


# --------------------------------------------------------------------------- #
# Predictor-Adapter (Schritt H)
# --------------------------------------------------------------------------- #
def test_predictor_host_advantage_only_when_not_neutral():
    model = DixonColesModel(
        teams=["Host", "Guest"],
        attack={"Host": 0.2, "Guest": 0.2}, defense={"Host": 0.1, "Guest": 0.1},
        home_adv=0.4, rho=-0.05, mean_attack=0.2, mean_defense=0.1,
    )
    pred = DixonColesPredictor(model=model, host_teams=frozenset({"Host"}))
    lam_neutral = pred("Host", "Guest", neutral=True)
    lam_home = pred("Host", "Guest", neutral=False)
    assert lam_home[0] > lam_neutral[0]   # Gastgeber daheim → höheres λ
    # Nicht-Gastgeber bekommt auch bei neutral=False keinen Bonus.
    pred2 = DixonColesPredictor(model=model, host_teams=frozenset())
    assert pred2("Host", "Guest", neutral=False) == pred2("Host", "Guest", neutral=True)
