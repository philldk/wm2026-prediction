"""
Match-Predictor-Strategien (Strategy-Pattern) für die Turnier-Simulation.

Ein ``MatchPredictor`` bildet (Heim, Gast, neutral) → (λ_home, λ_away) ab, also die
erwarteten Tore beider Teams als Poisson-Raten. Die Turnier-Simulation (``src/simulate.py``)
ist damit komplett vom konkreten Modell entkoppelt:

  - ``EloMatchPredictor``   — datenkalibrierter Baseline-Predictor (nur ELO, kein Scrape,
                              kein PyTorch). Läuft sofort gegen die vorhandenen Parquets.
  - ``NeuralMatchPredictor``— optionaler Adapter auf das Team-Siamese-NN (Phase 0), falls
                              ein trainiertes ``outputs/model.pt`` und PyTorch vorhanden sind.

Sobald das Spielermodell (Phase 2, Konzept §4) steht, wird es einfach als weitere
``MatchPredictor``-Implementierung eingehängt — die Simulation bleibt unverändert.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from src import config

# --- Kalibrierungs-Defaults (Fallback, falls keine Historie ladbar) ---
_DEFAULT_MU_TOTAL = 2.6      # Ø Tore pro Länderspiel (modern)
_DEFAULT_BETA = 0.0045       # Tor-Supremacy pro ELO-Punkt Differenz
_DEFAULT_HOME_EFFECT = 0.35  # Tor-Bonus für Heimvorteil (nur Gastgeber, nicht-neutral)
_DEFAULT_ELO = 1500.0
_LAMBDA_FLOOR = 0.2
_LAMBDA_CEIL = 6.0
_CALIBRATION_FROM_YEAR = 2010


def _clamp(value: float, lo: float = _LAMBDA_FLOOR, hi: float = _LAMBDA_CEIL) -> float:
    """Schneller Skalar-Clamp (Hot-Path; ~1 Mio Aufrufe pro Simulation)."""
    return lo if value < lo else hi if value > hi else value


class MatchPredictor(Protocol):
    """Bildet ein Spiel auf erwartete Tore (Poisson-Raten) ab."""

    def __call__(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        ...


@dataclass(frozen=True)
class EloGoalModel:
    """Kalibrierte Konstanten der ELO→Tore-Abbildung."""

    mu_total: float = _DEFAULT_MU_TOTAL
    beta: float = _DEFAULT_BETA
    home_effect: float = _DEFAULT_HOME_EFFECT
    n_calibration_matches: int = 0


def calibrate_elo_goal_model(
    elo_history: pd.DataFrame,
    matches: pd.DataFrame,
    from_year: int = _CALIBRATION_FROM_YEAR,
) -> EloGoalModel:
    """
    Schätzt mu_total / beta / home_effect aus der leakage-freien ELO-Historie.

    Regression (kleinste Quadrate):  goal_diff ≈ beta * elo_diff + home_effect * home_flag
    mu_total                         := mittlere Gesamttoranzahl im Zeitraum.

    Beide Tabellen werden über ``match_id`` gejoint; es werden nur Spiele ab ``from_year``
    verwendet (moderne Scoring-Raten).
    """
    elo_cols = ["match_id", "home_elo_pre", "away_elo_pre"]
    merged = matches.merge(elo_history[elo_cols], on="match_id", how="inner")
    merged = merged[merged["date"].dt.year >= from_year]
    if len(merged) < 100:
        return EloGoalModel()  # zu wenig Daten → Defaults

    elo_diff = (merged["home_elo_pre"] - merged["away_elo_pre"]).to_numpy(dtype=float)
    home_flag = (~merged["neutral"].astype(bool)).to_numpy(dtype=float)
    goal_diff = (merged["home_score"] - merged["away_score"]).to_numpy(dtype=float)

    # Design-Matrix [elo_diff, home_flag] ohne Intercept (neutral & elo-gleich → gd≈0)
    design = np.column_stack([elo_diff, home_flag])
    coeffs, *_ = np.linalg.lstsq(design, goal_diff, rcond=None)
    beta, home_effect = float(coeffs[0]), float(coeffs[1])

    mu_total = float((merged["home_score"] + merged["away_score"]).mean())

    return EloGoalModel(
        mu_total=mu_total,
        beta=beta,
        home_effect=home_effect,
        n_calibration_matches=int(len(merged)),
    )


@dataclass
class EloMatchPredictor:
    """
    Baseline-Predictor: erwartete Tore aus ELO-Differenz + (optionalem) Heimvorteil.

    λ_home = clamp((mu_total + Δ) / 2),  λ_away = clamp((mu_total − Δ) / 2)
    mit Δ = beta * (elo_home − elo_away) + home_effect * home_flag.
    """

    elo: dict[str, float]
    model: EloGoalModel = field(default_factory=EloGoalModel)
    host_teams: frozenset[str] = frozenset()
    default_elo: float = _DEFAULT_ELO
    _warned: set[str] = field(default_factory=set, repr=False)

    def _rating(self, team: str) -> float:
        if team not in self.elo and team not in self._warned:
            print(f"  [warn] kein ELO für '{team}' → Default {self.default_elo:.0f}")
            self._warned.add(team)
        return self.elo.get(team, self.default_elo)

    def expected_goals(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        elo_diff = self._rating(home) - self._rating(away)
        # Heimvorteil nur, wenn das nominelle Heimteam Gastgeber ist und nicht neutral.
        home_flag = 1.0 if (not neutral and home in self.host_teams) else 0.0
        delta = self.model.beta * elo_diff + self.model.home_effect * home_flag
        lam_home = _clamp((self.model.mu_total + delta) / 2.0)
        lam_away = _clamp((self.model.mu_total - delta) / 2.0)
        return lam_home, lam_away

    def __call__(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        return self.expected_goals(home, away, neutral)


def _load_elo_dict(path: Path) -> dict[str, float]:
    df = pd.read_parquet(path)
    return dict(zip(df["team"], df["elo"].astype(float)))


def build_elo_predictor(host_teams: frozenset[str] = frozenset()) -> EloMatchPredictor:
    """Lädt ELO + Kalibrierung aus ``data/processed`` und baut den Baseline-Predictor."""
    elo = _load_elo_dict(config.PROCESSED_DIR / "elo_current.parquet")
    model = EloGoalModel()
    elo_hist_path = config.PROCESSED_DIR / "elo_history.parquet"
    matches_path = config.PROCESSED_DIR / "matches.parquet"
    if elo_hist_path.exists() and matches_path.exists():
        model = calibrate_elo_goal_model(
            pd.read_parquet(elo_hist_path),
            pd.read_parquet(matches_path),
        )
    return EloMatchPredictor(elo=elo, model=model, host_teams=host_teams)
