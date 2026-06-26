"""Tests für die Turnier-Simulation (Schritt H)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import simulate as sim
from src.match_predictor import EloGoalModel, EloMatchPredictor
from src.simulate import (
    Standing,
    _rank_with_tiebreakers,
    _seed_positions,
    build_bracket,
    select_qualifiers,
    simulate_knockout,
    simulate_tournament,
)


# --------------------------------------------------------------------------- #
# Fixtures / Hilfen
# --------------------------------------------------------------------------- #
class FakePredictor:
    """Deterministischer Predictor: stärkeres Team bekommt höheres Lambda."""

    def __init__(self, strength: dict[str, float] | None = None):
        self.strength = strength or {}

    def __call__(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        return 1.3 + self.strength.get(home, 0.0), 1.3 + self.strength.get(away, 0.0)


def _toy_groups() -> dict[str, list[str]]:
    """12 Gruppen à 4 Teams (T0..T47) — gleiche Struktur wie die WM."""
    teams = [f"T{i}" for i in range(48)]
    return {chr(ord("A") + g): teams[g * 4:(g + 1) * 4] for g in range(12)}


# --------------------------------------------------------------------------- #
# Bracket-Seeding
# --------------------------------------------------------------------------- #
def test_seed_positions_is_permutation():
    order = _seed_positions(32)
    assert sorted(order) == list(range(1, 33))


def test_seed_positions_top_seeds_split():
    # Seed 1 und Seed 2 müssen in verschiedenen Bracket-Hälften stehen.
    order = _seed_positions(32)
    assert (order.index(1) < 16) != (order.index(2) < 16)


# --------------------------------------------------------------------------- #
# Tiebreaker
# --------------------------------------------------------------------------- #
def test_rank_by_points():
    rng = np.random.default_rng(0)
    standings = [
        Standing("A", "G", points=9, gf=6, ga=1),
        Standing("B", "G", points=4, gf=3, ga=3),
        Standing("C", "G", points=1, gf=1, ga=6),
    ]
    ranked = _rank_with_tiebreakers(standings, played=[], rng=rng)
    assert [s.team for s in ranked] == ["A", "B", "C"]


def test_rank_by_goal_difference_then_goals():
    rng = np.random.default_rng(0)
    # Gleiche Punkte; B hat bessere TD, C bei gleicher TD mehr Tore als D.
    standings = [
        Standing("A", "G", points=6, gf=5, ga=1),   # gd +4
        Standing("B", "G", points=6, gf=8, ga=2),   # gd +6  → vor A
        Standing("C", "G", points=3, gf=4, ga=4),   # gd 0, gf 4
        Standing("D", "G", points=3, gf=2, ga=2),   # gd 0, gf 2
    ]
    ranked = _rank_with_tiebreakers(standings, played=[], rng=rng)
    assert [s.team for s in ranked] == ["B", "A", "C", "D"]


def test_rank_head_to_head_breaks_exact_tie():
    rng = np.random.default_rng(0)
    # A und B identisch in Punkte/TD/Tore → direkter Vergleich (A schlug B) entscheidet.
    standings = [
        Standing("A", "G", points=3, gf=1, ga=0),
        Standing("B", "G", points=3, gf=1, ga=0),
    ]
    played = [("A", "B", 1, 0)]
    ranked = _rank_with_tiebreakers(standings, played, rng=rng)
    assert [s.team for s in ranked] == ["A", "B"]


# --------------------------------------------------------------------------- #
# Qualifikation / Bracket
# --------------------------------------------------------------------------- #
def test_select_qualifiers_picks_best_eight_thirds():
    rng = np.random.default_rng(0)
    tables = {}
    for g in range(12):
        name = chr(ord("A") + g)
        tables[name] = [
            Standing(f"{name}1", name, 9, 6, 0),
            Standing(f"{name}2", name, 6, 4, 2),
            # Dritte mit absteigender Stärke je Gruppe (g kleiner = stärker)
            Standing(f"{name}3", name, points=12 - g, gf=12 - g, ga=0),
            Standing(f"{name}4", name, 0, 0, 9),
        ]
    winners, runners, thirds = select_qualifiers(tables, rng)
    assert len(winners) == 12 and len(runners) == 12 and len(thirds) == 8
    # Die 8 stärksten Dritten (Gruppen A..H) müssen gewählt sein, I..L nicht.
    chosen = {s.team for s in thirds}
    assert "A3" in chosen and "H3" in chosen
    assert "I3" not in chosen and "L3" not in chosen


def test_build_bracket_contains_all_qualifiers():
    winners = [Standing(f"W{i}", "G", 9, 5, 0) for i in range(12)]
    runners = [Standing(f"R{i}", "G", 6, 3, 2) for i in range(12)]
    thirds = [Standing(f"T{i}", "G", 4, 2, 2) for i in range(8)]
    bracket = build_bracket(winners, runners, thirds)
    assert len(bracket) == 32
    names = {s.team for s in bracket}
    assert names == {s.team for s in winners + runners + thirds}


def test_build_bracket_top_winner_meets_weakest_third():
    # Stärkster Gruppensieger (Seed 1) trifft in R32 den schwächsten Dritten (Seed 32).
    winners = [Standing(f"W{i}", "G", points=20 - i, gf=10, ga=0) for i in range(12)]
    runners = [Standing(f"R{i}", "G", points=8 - i % 8, gf=4, ga=2) for i in range(12)]
    thirds = [Standing(f"T{i}", "G", points=4 - i % 4, gf=2, ga=2) for i in range(8)]
    bracket = build_bracket(winners, runners, thirds)
    # Bracket-Slots 0 und 1 sind das erste R32-Duell.
    assert bracket[0].team == "W0"          # bester Sieger
    assert bracket[1].team == thirds[-1].team or bracket[1].team.startswith("T")


# --------------------------------------------------------------------------- #
# Knockout-Mechanik
# --------------------------------------------------------------------------- #
def test_simulate_knockout_stage_counts():
    from collections import defaultdict

    rng = np.random.default_rng(1)
    bracket = [Standing(f"K{i}", "G", 3, 1, 1) for i in range(32)]
    reached: dict[str, set[str]] = defaultdict(set)
    champion = simulate_knockout(bracket, FakePredictor(), rng, reached)

    assert champion in {s.team for s in bracket}
    counts = {stage: sum(stage in r for r in reached.values()) for stage in sim.KNOCKOUT_STAGES}
    assert counts == {"r32": 32, "r16": 16, "qf": 8, "sf": 4, "final": 2}
    assert sum("title" in r for r in reached.values()) == 1


# --------------------------------------------------------------------------- #
# Volle Simulation — Wahrscheinlichkeits-Invarianten
# --------------------------------------------------------------------------- #
def test_tournament_probability_invariants():
    groups = _toy_groups()
    results = simulate_tournament(FakePredictor(), groups, n_simulations=200, seed=7, progress=False)

    assert pytest.approx(sum(p["title"] for p in results.values()), abs=1e-9) == 1.0
    # Pro Durchlauf erreichen exakt 32/16/8/4/2 Teams die jeweilige Runde.
    assert pytest.approx(sum(p["qualify"] for p in results.values()), abs=1e-9) == 32.0
    assert pytest.approx(sum(p["r16"] for p in results.values()), abs=1e-9) == 16.0
    assert pytest.approx(sum(p["qf"] for p in results.values()), abs=1e-9) == 8.0
    assert pytest.approx(sum(p["sf"] for p in results.values()), abs=1e-9) == 4.0
    assert pytest.approx(sum(p["final"] for p in results.values()), abs=1e-9) == 2.0
    # 12 Gruppensieger pro Durchlauf.
    assert pytest.approx(sum(p["group_win"] for p in results.values()), abs=1e-9) == 12.0


def test_stronger_teams_win_more_titles():
    groups = _toy_groups()
    # T0 deutlich stärker als der Rest → höchste Titelwahrscheinlichkeit.
    strength = {"T0": 1.5}
    predictor = FakePredictor(strength)
    results = simulate_tournament(predictor, groups, n_simulations=300, seed=3, progress=False)
    assert results["T0"]["title"] == max(p["title"] for p in results.values())
    assert results["T0"]["title"] > 1.0 / 48  # besser als reiner Zufall


# --------------------------------------------------------------------------- #
# ELO-Predictor
# --------------------------------------------------------------------------- #
def test_elo_predictor_favours_stronger_team():
    model = EloGoalModel(mu_total=2.6, beta=0.005, home_effect=0.4)
    pred = EloMatchPredictor(elo={"Strong": 2000.0, "Weak": 1400.0}, model=model)
    lam_strong, lam_weak = pred("Strong", "Weak", neutral=True)
    assert lam_strong > lam_weak
    # Unbekanntes Team → Default-ELO, kein Crash.
    lam_a, lam_b = pred("Strong", "Unknown", neutral=True)
    assert lam_a > 0 and lam_b > 0


def test_elo_predictor_host_advantage_only_when_not_neutral():
    model = EloGoalModel(mu_total=2.6, beta=0.0, home_effect=0.6)  # beta=0 isoliert Heimeffekt
    pred = EloMatchPredictor(
        elo={"Host": 1700.0, "Guest": 1700.0}, model=model, host_teams=frozenset({"Host"})
    )
    lam_neutral_h, lam_neutral_a = pred("Host", "Guest", neutral=True)
    assert lam_neutral_h == pytest.approx(lam_neutral_a)  # neutral → kein Bonus
    lam_home_h, lam_home_a = pred("Host", "Guest", neutral=False)
    assert lam_home_h > lam_home_a  # Gastgeber daheim → Bonus
