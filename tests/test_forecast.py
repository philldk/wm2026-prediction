"""Tests für die Gruppenphasen-Tor-Prognose."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.forecast import (_expected_table, _score_matrix, forecast_group,
                          forecast_match)
from src.models.dixon_coles import DixonColesModel


def _model(teams, home_adv=0.4, rho=-0.05) -> DixonColesModel:
    return DixonColesModel(
        teams=teams,
        attack={t: 0.0 for t in teams}, defense={t: 0.0 for t in teams},
        home_adv=home_adv, rho=rho, mean_attack=0.0, mean_defense=0.0,
    )


def test_score_matrix_normalised():
    m = _score_matrix(1.6, 1.1, rho=-0.05)
    assert m.sum() == pytest.approx(1.0, abs=1e-9)
    assert (m >= 0).all()


def test_forecast_match_probs_sum_to_one():
    model = _model(["A", "B"])
    f = forecast_match(model, "A", "B")
    assert f.p_home + f.p_draw + f.p_away == pytest.approx(1.0, abs=1e-6)
    assert 0 <= f.score_home <= 8 and 0 <= f.score_away <= 8


def test_neutral_equal_teams_symmetric():
    # Zwei gleich starke Nicht-Gastgeber an neutralem Ort → gleiche erwartete Tore.
    model = _model(["A", "B"])
    f = forecast_match(model, "A", "B")
    assert f.lam_home == pytest.approx(f.lam_away)
    assert f.p_home == pytest.approx(f.p_away, abs=1e-6)


def test_host_advantage_orientation():
    # "United States" ist Gastgeber → bekommt Heimvorteil, egal ob als t1 oder t2 übergeben.
    model = _model(["United States", "Rival"])
    f1 = forecast_match(model, "United States", "Rival")
    assert f1.lam_home > f1.lam_away            # US als Heim
    f2 = forecast_match(model, "Rival", "United States")
    assert f2.lam_away > f2.lam_home            # US als "Gast", aber λ trotzdem höher
    assert f1.lam_home == pytest.approx(f2.lam_away)


def test_forecast_group_has_all_pairings():
    model = _model(["A", "B", "C", "D"])
    matches = forecast_group(model, ["A", "B", "C", "D"])
    assert len(matches) == 6                    # 4 Teams → 6 Spiele
    pairs = {(m.home, m.away) for m in matches}
    assert ("A", "B") in pairs and ("C", "D") in pairs


def test_wm2026_groups_structure():
    # 12 Gruppen × 4 verschiedene Teams = 48 eindeutige.
    from wm2026_groups import ALL_TEAMS, WM2026_GROUPS
    assert len(WM2026_GROUPS) == 12
    assert all(len(t) == 4 for t in WM2026_GROUPS.values())
    assert len(ALL_TEAMS) == 48 and len(set(ALL_TEAMS)) == 48


def test_wm2026_group_teams_known_to_data():
    # Alle 48 Team-Namen müssen in den Ergebnisdaten existieren (sonst Default-Rating).
    import pandas as pd
    from wm2026_groups import ALL_TEAMS
    path = Path(__file__).parent.parent / "data" / "processed" / "matches.parquet"
    if not path.exists():
        pytest.skip("matches.parquet nicht vorhanden")
    m = pd.read_parquet(path, columns=["home_team", "away_team"])
    known = set(m["home_team"]) | set(m["away_team"])
    missing = [t for t in ALL_TEAMS if t not in known]
    assert missing == [], f"Unbekannte Team-Namen (Schreibweise prüfen): {missing}"


def test_expected_table_points_in_range():
    teams = ["A", "B", "C", "D"]
    model = _model(teams)
    table = _expected_table(teams, forecast_group(model, teams))
    assert len(table) == 4
    # Jedes Team spielt 3 Spiele → erwartete Punkte in [0, 9].
    for _, pts, _, _ in table:
        assert 0.0 <= pts <= 9.0
    # absteigend nach Punkten sortiert
    assert table == sorted(table, key=lambda r: (r[1], r[2], r[3]), reverse=True)
