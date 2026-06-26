"""Tests für das Feature-Engineering (Schritt D) — Fokus: Leakage-Sicherheit."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.build import build_match_features


def _matches(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["match_id"] = range(len(df))
    if "neutral" not in df:
        df["neutral"] = True
    return df


def test_first_match_has_no_history():
    m = _matches([{"date": "2020-01-01", "home_team": "A", "away_team": "B",
                   "home_score": 3, "away_score": 0}])
    f = build_match_features(m)
    assert np.isnan(f.loc[0, "home_form_attack"])      # kein Vorwissen
    assert f.loc[0, "home_experience"] == 0.0


def test_features_use_only_past_matches():
    # A erzielt Tag 1: 3, Tag 2: 1. Das Feature für Tag-2-Spiel darf NUR Tag 1 kennen.
    m = _matches([
        {"date": "2020-01-01", "home_team": "A", "away_team": "B", "home_score": 3, "away_score": 0},
        {"date": "2020-01-08", "home_team": "A", "away_team": "C", "home_score": 1, "away_score": 0},
        {"date": "2020-01-15", "home_team": "A", "away_team": "D", "home_score": 2, "away_score": 2},
    ])
    f = build_match_features(m, half_life=10_000)  # quasi kein Decay
    assert np.isnan(f.loc[0, "home_form_attack"])
    assert f.loc[1, "home_form_attack"] == pytest.approx(3.0)        # nur Tag-1-Spiel (exakt)
    assert f.loc[2, "home_form_attack"] == pytest.approx(2.0, abs=0.05)  # ~Mittel aus 3 und 1
    # Das aktuelle Ergebnis darf nie in seine eigenen Features einfließen.
    assert f.loc[2, "home_goals"] == 2 and f.loc[2, "away_goals"] == 2


def test_time_decay_weights_recent_more():
    # Alt: 0 Tore, jüngst: 4 Tore → decay-gewichtetes Mittel > einfaches Mittel (2.0).
    m = _matches([
        {"date": "2018-01-01", "home_team": "A", "away_team": "B", "home_score": 0, "away_score": 0},
        {"date": "2021-01-01", "home_team": "A", "away_team": "C", "home_score": 4, "away_score": 0},
        {"date": "2021-02-01", "home_team": "A", "away_team": "D", "home_score": 0, "away_score": 0},
    ])
    f = build_match_features(m, half_life=365)
    assert f.loc[2, "home_form_attack"] > 2.0


def test_scorer_depth_counts_distinct_recent_scorers():
    m = _matches([
        {"date": "2023-01-01", "home_team": "A", "away_team": "B", "home_score": 2, "away_score": 0},
        {"date": "2023-02-01", "home_team": "A", "away_team": "C", "home_score": 1, "away_score": 0},
        {"date": "2023-03-01", "home_team": "A", "away_team": "D", "home_score": 0, "away_score": 0},
    ])
    gs = pd.DataFrame({
        "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-02-01"]),
        "team": ["A", "A", "A"],
        "scorer": ["Player X", "Player Y", "Player X"],  # X,Y dann X → 2 verschiedene
        "own_goal": [False, False, False],
    })
    f = build_match_features(m, goalscorers=gs)
    assert f.loc[0, "home_scorer_depth"] == 0.0          # noch keine Historie
    assert f.loc[1, "home_scorer_depth"] == 2.0          # X, Y aus Spiel 1
    assert f.loc[2, "home_scorer_depth"] == 2.0          # X, Y (X doppelt zählt einmal)


def test_elo_joined_from_history():
    m = _matches([{"date": "2020-01-01", "home_team": "A", "away_team": "B",
                   "home_score": 1, "away_score": 0}])
    elo = pd.DataFrame({"match_id": [0], "home_elo_pre": [1800.0], "away_elo_pre": [1600.0]})
    f = build_match_features(m, elo_history=elo)
    assert f.loc[0, "home_elo"] == 1800.0 and f.loc[0, "away_elo"] == 1600.0
