"""Tests für die StatsBomb-Parsing-Helfer (Schritt B) — netzwerkfrei."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingest.statsbomb import (
    _approx_minutes,
    _clean_str,
    _first_position,
    _is_starter,
    _parse_clock,
)


@pytest.mark.parametrize("raw,expected", [
    ("64:10", 64 + 10 / 60.0),
    ("90:00", 90.0),
    ("0:00", 0.0),
    (None, None),
    ("kaputt", None),
    ("", None),
])
def test_parse_clock(raw, expected):
    assert _parse_clock(raw) == expected


def test_clean_str_is_nan_safe():
    # float('nan') ist in Python truthy → genau dieser Fallstrick wird hier abgesichert.
    assert _clean_str(float("nan")) is None
    assert _clean_str(None) is None
    assert _clean_str("   ") is None
    assert _clean_str("Kevin De Bruyne") == "Kevin De Bruyne"


def test_is_starter():
    starting = [{"position": "Center Forward", "start_reason": "Starting XI"}]
    sub = [{"position": "Center Forward", "start_reason": "Substitution - On"}]
    assert _is_starter(starting) is True
    assert _is_starter(sub) is False
    assert _is_starter([]) is False
    assert _is_starter(None) is False


def test_first_position():
    assert _first_position([{"position": "Goalkeeper"}, {"position": "Center Back"}]) == "Goalkeeper"
    assert _first_position([]) is None


def test_approx_minutes_full_and_partial():
    # Spielt durch (kein 'to' → bis Spielende).
    full = [{"from": "00:00", "to": None}]
    assert _approx_minutes(full) == 90.0
    # Ausgewechselt zur 64. Minute.
    partial = [{"from": "00:00", "to": "64:10"}]
    assert _approx_minutes(partial) == pytest.approx(64.2, abs=0.1)
    # Mehrere Intervalle (taktischer Positionswechsel) summieren sich.
    multi = [{"from": "00:00", "to": "76:14"}, {"from": "76:14", "to": None}]
    assert _approx_minutes(multi) == pytest.approx(90.0, abs=0.1)
    assert _approx_minutes([]) == 0.0
