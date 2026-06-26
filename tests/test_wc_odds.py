"""Tests für den WM-2026-Quoten-Ingest (ESPN/DraftKings)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingest.wc_odds import american_to_decimal, parse_scoreboard


def test_american_to_decimal():
    assert american_to_decimal(100) == pytest.approx(2.0)
    assert american_to_decimal(-100) == pytest.approx(2.0)
    assert american_to_decimal(150) == pytest.approx(2.5)
    assert american_to_decimal(-200) == pytest.approx(1.5)
    assert american_to_decimal(-250) == pytest.approx(1.4)


def _payload(home="Czechia", away="Türkiye"):
    return {"events": [{
        "date": "2026-06-12T02:00Z",
        "competitions": [{
            "competitors": [
                {"homeAway": "home", "team": {"displayName": home}},
                {"homeAway": "away", "team": {"displayName": away}},
            ],
            "odds": [{
                "provider": {"name": "DraftKings"},
                "moneyline": {
                    "home": {"open": {"odds": "-170"}, "close": {"odds": "-250"}},
                    "away": {"open": {"odds": "+500"}, "close": {"odds": "+800"}},
                    "draw": {"open": {"odds": "+295"}, "close": {"odds": "+350"}},
                },
                "overUnder": 2.5,
                "total": {
                    "over": {"close": {"line": "o2.5", "odds": "+115"}},
                    "under": {"close": {"line": "u2.5", "odds": "-145"}},
                },
            }],
        }],
    }]}


def test_parse_scoreboard_devigged_probs():
    df = parse_scoreboard(_payload())
    assert len(df) == 1
    r = df.iloc[0]
    assert r["p_home"] + r["p_draw"] + r["p_away"] == pytest.approx(1.0, abs=1e-12)
    assert r["overround"] > 1.0                  # Overround vorhanden, aber entfernt
    assert r["p_home"] > r["p_draw"] > r["p_away"]   # -250 Favorit
    # Schlussquote (close) wird genutzt: -250 → 1.4 → roh 0.714
    assert 1.0 / american_to_decimal(-250) == pytest.approx(0.714, abs=1e-3)


def test_parse_scoreboard_normalises_names():
    df = parse_scoreboard(_payload())
    assert df.iloc[0]["home_team"] == "Czech Republic"
    assert df.iloc[0]["away_team"] == "Turkey"


def test_parse_scoreboard_total_market():
    r = parse_scoreboard(_payload()).iloc[0]
    assert r["total_line"] == pytest.approx(2.5)
    inv_o = 1.0 / american_to_decimal(115)
    inv_u = 1.0 / american_to_decimal(-145)
    assert r["p_over"] == pytest.approx(inv_o / (inv_o + inv_u), abs=1e-12)
    assert 0.0 < r["p_over"] < 0.5               # Under ist Favorit


def test_parse_scoreboard_skips_event_without_odds():
    payload = _payload()
    payload["events"][0]["competitions"][0]["odds"] = []
    assert parse_scoreboard(payload).empty
