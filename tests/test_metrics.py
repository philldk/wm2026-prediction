"""Tests für die Prognose-Metriken (Schritt G)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import metrics


def test_rps_perfect_is_zero():
    probs = np.array([[1.0, 0.0, 0.0]])
    assert metrics.ranked_probability_score(probs, np.array([0])) == pytest.approx(0.0)


def test_rps_worst_is_one():
    # Sicher Auswärts getippt, Heim passiert → maximale Distanz → RPS 1.
    probs = np.array([[0.0, 0.0, 1.0]])
    assert metrics.ranked_probability_score(probs, np.array([0])) == pytest.approx(1.0)


def test_rps_one_step_off_is_half():
    # Sicher Unentschieden getippt, Heim passiert → Distanz 1 → RPS 0.5.
    probs = np.array([[0.0, 1.0, 0.0]])
    assert metrics.ranked_probability_score(probs, np.array([0])) == pytest.approx(0.5)


def test_log_loss():
    probs = np.array([[0.7, 0.2, 0.1]])
    assert metrics.log_loss(probs, np.array([0])) == pytest.approx(-np.log(0.7))


def test_accuracy():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]])
    assert metrics.accuracy(probs, np.array([0, 0])) == pytest.approx(0.5)


def test_poisson_deviance_zero_when_lambda_equals_k():
    k = np.array([2.0, 1.0, 3.0])
    assert metrics.poisson_deviance(k, k) == pytest.approx(0.0, abs=1e-6)


def test_outcomes_from_goals():
    hg = np.array([2, 1, 0]); ag = np.array([1, 1, 2])
    assert list(metrics.outcomes_from_goals(hg, ag)) == [0, 1, 2]
