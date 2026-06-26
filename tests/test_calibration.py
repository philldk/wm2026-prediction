"""Tests für Quoten-Umrechnung, Temperatur-Kalibrierung und Outcome-Probs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.calibrate_odds import _implied_probs
from src.ensemble import _temperature
from src.evaluate import _independent_outcome_probs


# --------------------------------------------------------------------------- #
# Buchmacher-Quoten → implizite Wahrscheinlichkeiten
# --------------------------------------------------------------------------- #
def test_implied_probs_normalised_and_favourite_highest():
    df = pd.DataFrame({"odds_h": [1.5], "odds_d": [4.0], "odds_a": [7.0]})
    p = _implied_probs(df)
    assert p.sum(axis=1)[0] == pytest.approx(1.0)        # Overround entfernt
    assert p[0, 0] > p[0, 1] > p[0, 2]                   # Favorit = höchste W'keit


def test_implied_probs_removes_overround():
    # Quoten mit ~10 % Overround → Summe der Rohwerte > 1, normalisiert = 1.
    df = pd.DataFrame({"odds_h": [2.0], "odds_d": [3.0], "odds_a": [3.0]})
    raw = 1/2.0 + 1/3.0 + 1/3.0
    assert raw > 1.0
    assert _implied_probs(df).sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Temperatur-Kalibrierung
# --------------------------------------------------------------------------- #
def test_temperature_identity_at_one():
    p = np.array([[0.6, 0.3, 0.1]])
    assert np.allclose(_temperature(p, 1.0), p)


def test_temperature_high_flattens_distribution():
    p = np.array([[0.7, 0.2, 0.1]])
    flat = _temperature(p, 3.0)
    assert flat.sum() == pytest.approx(1.0)
    # höhere Temperatur → näher an Gleichverteilung (Spitze sinkt)
    assert flat[0, 0] < p[0, 0]
    assert flat[0, 2] > p[0, 2]


# --------------------------------------------------------------------------- #
# Unabhängige Poisson-Outcome-Probs
# --------------------------------------------------------------------------- #
def test_independent_outcome_probs_sum_to_one():
    p = _independent_outcome_probs(np.array([1.5, 2.0]), np.array([1.0, 1.0]))
    assert np.allclose(p.sum(axis=1), 1.0)


def test_independent_outcome_probs_stronger_home_more_likely():
    p = _independent_outcome_probs(np.array([2.5]), np.array([0.8]))
    assert p[0, 0] > p[0, 2]   # hohe Heim-λ → Heimsieg wahrscheinlicher als Auswärts
