"""
Prognose-Metriken (Konzept §6). Standard für Fußball-1X2:
  - **RPS** (Ranked Probability Score) — bestraft Fehlprognosen distanzgewichtet
    (Heim/Unentschieden/Auswärts sind geordnet) → das Hauptmaß.
  - Log-Loss / Brier auf den Ausgang.
  - Poisson-Devianz auf die Toranzahl.
Niedriger ist überall besser.
"""
from __future__ import annotations

import numpy as np

OUTCOMES = ("home", "draw", "away")


def ranked_probability_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """
    Mittlerer RPS für geordnete 3-Klassen-Prognosen.
    probs: (N, 3) in Reihenfolge (home, draw, away); outcomes: (N,) in {0,1,2}.
    RPS = 1/(r-1) · Σ_{i=1}^{r-1} ( Σ_{j≤i}(p_j − o_j) )²
    """
    probs = np.asarray(probs, dtype=float)
    n, r = probs.shape
    onehot = np.zeros((n, r))
    onehot[np.arange(n), outcomes] = 1.0
    cum_p = np.cumsum(probs, axis=1)
    cum_o = np.cumsum(onehot, axis=1)
    # nur die ersten r-1 kumulativen Differenzen zählen
    return float(np.mean(np.sum((cum_p[:, :-1] - cum_o[:, :-1]) ** 2, axis=1) / (r - 1)))


def log_loss(probs: np.ndarray, outcomes: np.ndarray, eps: float = 1e-12) -> float:
    probs = np.clip(np.asarray(probs, dtype=float), eps, 1.0)
    n = len(outcomes)
    return float(-np.mean(np.log(probs[np.arange(n), outcomes])))


def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=float)
    n, r = probs.shape
    onehot = np.zeros((n, r))
    onehot[np.arange(n), outcomes] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def accuracy(probs: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean(np.argmax(np.asarray(probs), axis=1) == outcomes))


def poisson_deviance(lam: np.ndarray, k: np.ndarray, eps: float = 1e-9) -> float:
    """Mittlere Poisson-Devianz (Tor-Vorhersage). k·log(k/λ) − (k − λ), ·2."""
    lam = np.clip(np.asarray(lam, dtype=float), eps, None)
    k = np.asarray(k, dtype=float)
    term = np.where(k > 0, k * np.log(k / lam), 0.0) - (k - lam)
    return float(np.mean(2.0 * term))


def outcomes_from_goals(home_goals: np.ndarray, away_goals: np.ndarray) -> np.ndarray:
    """0=Heimsieg, 1=Unentschieden, 2=Auswärtssieg."""
    hg = np.asarray(home_goals); ag = np.asarray(away_goals)
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
