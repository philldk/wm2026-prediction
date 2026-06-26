"""Tests für das Torschuss-Ranking (src/shots.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.shots import top_country, top_shooters


def _row(player, nation, season="2025-2026", sh=10, sot=4, team="FC Test", born=2000):
    return {"player": player, "nation": nation, "__season": season, "born": born,
            "team": team, "Standard_Sh": sh, "Standard_SoT": sot}


def _df(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_top_shooters_sorted_and_mapped_to_country():
    df = _df([
        _row("A. Stürmer", "FRA", sh=100, sot=40),
        _row("B. Flügel", "ENG", sh=120, sot=50),
        _row("C. Zehner", "GER", sh=90, sot=55),
    ])
    t = top_shooters(df, wc_only=True, metric="sh")
    assert list(t["player"]) == ["B. Flügel", "A. Stürmer", "C. Zehner"]
    assert list(t["country"]) == ["England", "France", "Germany"]   # FIFA-Code → Land


def test_winter_transfer_is_aggregated():
    df = _df([
        _row("J. Wandert", "POR", sh=60, sot=20, team="Klub Alt"),
        _row("J. Wandert", "POR", sh=40, sot=15, team="Klub Neu"),
    ])
    t = top_shooters(df, wc_only=True)
    assert len(t) == 1
    r = t.iloc[0]
    assert r["shots"] == 100 and r["shots_on_target"] == 35
    assert r["teams"] == "Klub Alt / Klub Neu"


def test_same_name_different_birthyear_not_merged():
    df = _df([
        _row("Doppelname", "BRA", sh=50, born=1999),
        _row("Doppelname", "BRA", sh=30, born=2004),
    ])
    t = top_shooters(df, wc_only=True)
    assert len(t) == 2


def test_default_season_is_latest_and_filter_works():
    df = _df([
        _row("Alt", "FRA", season="2024-2025", sh=200),
        _row("Neu", "FRA", season="2025-2026", sh=50),
    ])
    assert list(top_shooters(df)["player"]) == ["Neu"]              # Default: aktuellste
    assert list(top_shooters(df, season="2024-2025")["player"]) == ["Alt"]


def test_wc_only_filters_non_participants():
    df = _df([
        _row("Teilnehmer", "FRA", sh=10),
        _row("Zuschauer", "ITA", sh=99),    # Italien ist nicht im WM-2026-Draw
    ])
    t = top_shooters(df, wc_only=True)
    assert list(t["player"]) == ["Teilnehmer"]
    t_all = top_shooters(df, wc_only=False)
    assert list(t_all["player"]) == ["Zuschauer", "Teilnehmer"]


def test_metric_sot_changes_ranking():
    df = _df([
        _row("Viel-Schießer", "FRA", sh=100, sot=20),
        _row("Präzise", "ENG", sh=80, sot=45),
    ])
    assert top_shooters(df, metric="sh").iloc[0]["player"] == "Viel-Schießer"
    assert top_shooters(df, metric="sot").iloc[0]["player"] == "Präzise"


def test_invalid_metric_raises():
    with pytest.raises(ValueError):
        top_shooters(_df([_row("X", "FRA")]), metric="xg")


def test_top_country_returns_headline():
    df = _df([_row("K. Mbappé", "FRA", sh=146, sot=63)])
    land, spieler, wert = top_country(top_shooters(df))
    assert (land, spieler, wert) == ("France", "K. Mbappé", 146.0)


def test_top_country_empty_raises():
    empty = top_shooters(_df([_row("X", "ITA")]), wc_only=True)   # ITA fliegt raus
    with pytest.raises(ValueError):
        top_country(empty)
