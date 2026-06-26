"""Tests für das player_id-Mapping (Schritt C)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingest.id_mapping import (
    PlayerRegistry,
    _canonical_id,
    add_goalscorers,
    normalize_country,
    normalize_name,
)


# --------------------------------------------------------------------------- #
# Normalisierung
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    ("Kylian Mbappé", "kylian mbappe"),
    ("İlkay Gündoğan", "ilkay gundogan"),
    ("Rasmus Højlund", "rasmus hojlund"),
    ("Son Heung-min", "son heung min"),
    ("  O'Brien  ", "o brien"),
    ("Cristiano  Ronaldo", "cristiano ronaldo"),
])
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


def test_normalize_name_handles_non_string():
    assert normalize_name(None) == ""
    assert normalize_name(float("nan")) == ""


@pytest.mark.parametrize("raw,expected", [
    ("IR Iran", "Iran"),
    ("Korea Republic", "South Korea"),
    ("Czechia", "Czech Republic"),
    ("Türkiye", "Turkey"),
    ("Spain", "Spain"),  # unverändert
])
def test_normalize_country_aliases(raw, expected):
    assert normalize_country(raw) == expected


@pytest.mark.parametrize("code,expected", [
    ("ENG", "England"),
    ("BRA", "Brazil"),
    ("KOR", "South Korea"),
    ("CIV", "Ivory Coast"),
    ("COD", "DR Congo"),
    ("SLV", "El Salvador"),
    ("IRL", "Republic of Ireland"),
])
def test_normalize_country_fifa_codes(code, expected):
    # Klub-FBref-Daten geben 3-Buchstaben-FIFA-Codes → müssen auf martj42-Namen brücken.
    assert normalize_country(code) == expected


def test_fifa_code_bridge_unifies_club_and_intl():
    # Klubspieler (nation='BRA') und Länderspiel-Torschütze ('Brazil') → eine ID.
    reg = PlayerRegistry()
    reg.upsert("Vinícius Júnior", "Brazil", source="goalscorers")
    pid, matched = reg.fuzzy_link("Vinícius Júnior", "BRA", source="fbref", birth_year=2000)
    assert matched is True
    assert reg.players[pid]["sources"] == {"goalscorers", "fbref"}
    assert reg.players[pid]["birth_year"] == 2000


def test_canonical_id_is_deterministic_and_unique():
    a = _canonical_id("lionel messi", "Argentina")
    b = _canonical_id("lionel messi", "Argentina")
    c = _canonical_id("lionel messi", "France")
    assert a == b
    assert a != c
    assert a == "argentina__lionel_messi"


# --------------------------------------------------------------------------- #
# Registry-Logik
# --------------------------------------------------------------------------- #
def test_upsert_same_player_collapses_and_accumulates():
    reg = PlayerRegistry()
    pid1 = reg.upsert("Lionel Messi", "Argentina", source="goalscorers")
    pid2 = reg.upsert("Lionel Messi", "Argentina", source="goalscorers")
    assert pid1 == pid2
    assert len(reg.players) == 1


def test_upsert_enriches_birth_year_and_pos():
    reg = PlayerRegistry()
    pid = reg.upsert("Harry Kane", "England", source="goalscorers")
    assert reg.players[pid]["birth_year"] is None
    reg.upsert("Harry Kane", "England", source="fbref", birth_year=1993, primary_pos="FW")
    assert reg.players[pid]["birth_year"] == 1993
    assert reg.players[pid]["primary_pos"] == "FW"
    assert reg.players[pid]["sources"] == {"goalscorers", "fbref"}


def test_fuzzy_link_matches_typo_within_country():
    reg = PlayerRegistry()
    reg.upsert("Lionel Messi", "Argentina", source="goalscorers")
    pid, matched = reg.fuzzy_link("Lionel Mesi", "Argentina", source="fbref", birth_year=1987)
    assert matched is True
    assert pid == "argentina__lionel_messi"
    assert reg.players[pid]["birth_year"] == 1987


def test_fuzzy_link_does_not_cross_country_boundary():
    reg = PlayerRegistry()
    reg.upsert("Lionel Messi", "Argentina", source="goalscorers")
    # Gleicher Name, andere Nation → KEIN Treffer (eigener Eintrag).
    pid, matched = reg.fuzzy_link("Lionel Messi", "France", source="fbref")
    assert matched is False
    assert pid == "france__lionel_messi"
    assert len(reg.players) == 2


def test_fuzzy_link_distinct_names_create_new():
    reg = PlayerRegistry()
    reg.upsert("Lionel Messi", "Argentina", source="goalscorers")
    pid, matched = reg.fuzzy_link("Cristiano Ronaldo", "Argentina", source="fbref")
    assert matched is False
    assert len(reg.players) == 2


def test_country_alias_unifies_sources():
    # goalscorers nutzt "South Korea", FBref "Korea Republic" → eine ID.
    reg = PlayerRegistry()
    reg.upsert("Son Heung-min", "South Korea", source="goalscorers")
    pid, matched = reg.fuzzy_link("Son Heung-min", "Korea Republic", source="fbref", birth_year=1992)
    assert matched is True
    assert reg.players[pid]["sources"] == {"goalscorers", "fbref"}


# --------------------------------------------------------------------------- #
# Own goals dürfen die Nation nicht verfälschen
# --------------------------------------------------------------------------- #
def test_add_goalscorers_excludes_own_goals():
    reg = PlayerRegistry()
    gs = pd.DataFrame({
        "scorer": ["Real Scorer", "Own Goaler", "Real Scorer"],
        "team": ["Brazil", "Brazil", "Brazil"],   # Own Goaler gehört eigentlich zum Gegner
        "own_goal": [False, True, False],
    })
    add_goalscorers(reg, gs)
    names = {p["name"] for p in reg.players.values()}
    assert "Real Scorer" in names
    assert "Own Goaler" not in names  # own-goal-Zeile wird ignoriert
    pid = _canonical_id("real scorer", "Brazil")
    assert reg.players[pid]["n_goals_intl"] == 2
