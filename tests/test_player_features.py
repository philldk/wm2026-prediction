"""Tests für Spieler-Feature-Helfer (neuronale Stufe 1) — netzwerkfrei."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.player_features import (NUM_FEATURES, PlayerVocab,
                                          _numeric_features, _position_group)
from src.ingest import espn


# --------------------------------------------------------------------------- #
# Positions-Gruppen — StatsBomb-Volltext UND ESPN-Kürzel
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pos,grp", [
    # StatsBomb (Volltext)
    ("Goalkeeper", "GK"), ("Left Center Back", "DF"), ("Right Wing Back", "DF"),
    ("Center Defensive Midfield", "MF"), ("Center Forward", "FW"), ("Left Wing", "FW"),
    # ESPN (Kürzel)
    ("G", "GK"), ("CD-L", "DF"), ("LB", "DF"), ("RB", "DF"),
    ("DM", "MF"), ("CM", "MF"), ("AM", "MF"),
    ("ST", "FW"), ("LW", "FW"), ("CF", "FW"),
    (None, "MF"), ("", "MF"),
])
def test_position_group(pos, grp):
    assert _position_group(pos) == grp


# --------------------------------------------------------------------------- #
# Numerische Features
# --------------------------------------------------------------------------- #
def test_numeric_features_shape_and_position_onehot():
    vocab = PlayerVocab(id_to_index={"x": 1}, intl_goals={"x": 30}, birth_year={"x": 1995.0})
    feat = _numeric_features("x", vocab, match_year=2021, pos="Center Forward")
    assert feat.shape == (NUM_FEATURES,)
    assert feat[0] == pytest.approx(np.log1p(30))     # log Länderspieltore
    assert feat[2:].tolist() == [0.0, 0.0, 0.0, 1.0]  # One-Hot GK/DF/MF/FW → FW


def test_numeric_features_unknown_player_defaults():
    vocab = PlayerVocab(id_to_index={}, intl_goals={}, birth_year={})
    feat = _numeric_features("ghost", vocab, match_year=2024, pos="G")
    assert feat[0] == 0.0                              # log1p(0)
    assert feat[2] == 1.0                              # GK One-Hot


def test_vocab_index_unknown_is_zero():
    vocab = PlayerVocab(id_to_index={"a": 1, "b": 2}, intl_goals={}, birth_year={})
    assert vocab.index("a") == 1
    assert vocab.index("missing") == 0
    assert vocab.size == 3                             # 2 Spieler + Unbekannt-Index


# --------------------------------------------------------------------------- #
# ESPN-Quartals-Fenster
# --------------------------------------------------------------------------- #
def test_espn_quarters_cover_year():
    q = espn._quarters(2024)
    assert q[0] == ("20240101", "20240331")
    assert q[-1] == ("20241001", "20241231")
    assert len(q) == 4
