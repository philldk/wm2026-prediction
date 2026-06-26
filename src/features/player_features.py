"""
Spieler-Feature-Aufbereitung für die neuronale Stufe 1 (Konzept §4).

Verknüpft StatsBomb-Aufstellungen (echte Start-XI + xG) mit der kanonischen
Spieler-Registry (`players.parquet`) und erzeugt pro Spiel trainierbare Arrays:
für Heim & Gast je die Start-XI als Menge von (Embedding-Index + numerische Features).

Numerische Spieler-Features (leakage-arm, aus Registry + Aufstellung):
  - log1p(Länderspieltore)   — Talent-/Angriffs-Prior aus der Karriere
  - Alter zum Spielzeitpunkt  — Karrierekurve
  - Positions-Gruppe (GK/DF/MF/FW) als One-Hot — aus der Aufstellung

Plus ein gelerntes **Embedding je Spieler** (Konzept §3.1: fängt Unquantifizierbares ab).
Aggregation der XI passiert permutationsinvariant im Modell (DeepSets).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.ingest.id_mapping import _canonical_id, normalize_country, normalize_name

MAX_PLAYERS = 14          # Start-XI + Puffer (Padding)
NUM_FEATURES = 6          # log_intl_goals, age_norm, GK, DF, MF, FW
_POS_GROUPS = ("GK", "DF", "MF", "FW")


def _position_group(pos: str | None) -> str:
    """Positions-Gruppe aus StatsBomb-Volltext ODER ESPN-Kürzeln (G/CD-L/LB/DM/ST/LW…)."""
    if not isinstance(pos, str) or not pos:
        return "MF"
    low = pos.lower()
    p = pos.upper()
    if "goalkeeper" in low or p == "G" or p.startswith("GK"):
        return "GK"
    if ("back" in low or p in {"LB", "RB", "CB", "WB", "RWB", "LWB"}
            or p.startswith("CD") or (p.startswith("D") and not p.startswith("DM"))):
        return "DF"
    if ("wing" in low or "forward" in low or "striker" in low
            or p.startswith(("ST", "CF", "SS")) or p in {"LW", "RW", "F", "FW"}):
        return "FW"
    if "midfield" in low or p.endswith("M") or p in {"M", "AM", "DM", "CM", "LM", "RM"}:
        return "MF"
    return "MF"


@dataclass
class PlayerVocab:
    """Abbildung kanonische player_id → Embedding-Index (0 = unbekannt)."""
    id_to_index: dict[str, int]
    intl_goals: dict[str, int]
    birth_year: dict[str, float]

    @property
    def size(self) -> int:
        return len(self.id_to_index) + 1  # +1 für den Unbekannt-Index 0

    def index(self, pid: str) -> int:
        return self.id_to_index.get(pid, 0)


def build_vocab(players: pd.DataFrame, lineup_ids: set[str]) -> PlayerVocab:
    """Embedding-Vokabular über alle in den Aufstellungen vorkommenden Spieler."""
    id_to_index = {pid: i + 1 for i, pid in enumerate(sorted(lineup_ids))}
    pl = players.set_index("player_id")
    intl = pl["n_goals_intl"].to_dict() if "n_goals_intl" in pl else {}
    birth = pl["birth_year"].to_dict() if "birth_year" in pl else {}
    return PlayerVocab(id_to_index, intl, birth)


def _player_canonical_id(name: str, country: str) -> str:
    return _canonical_id(normalize_name(name), normalize_country(country))


def _numeric_features(pid: str, vocab: PlayerVocab, match_year: int, pos: str) -> np.ndarray:
    goals = vocab.intl_goals.get(pid, 0) or 0
    by = vocab.birth_year.get(pid, np.nan)
    age = (match_year - by) if (by is not None and not np.isnan(by)) else 26.0
    grp = _position_group(pos)
    onehot = [1.0 if grp == g else 0.0 for g in _POS_GROUPS]
    return np.array([np.log1p(goals), (age - 26.0) / 6.0, *onehot], dtype=np.float32)


@dataclass
class TrainingData:
    home_idx: np.ndarray      # (N, P)
    away_idx: np.ndarray
    home_num: np.ndarray      # (N, P, F)
    away_num: np.ndarray
    home_mask: np.ndarray     # (N, P)  1=echter Spieler
    away_mask: np.ndarray
    home_goals: np.ndarray    # (N,)
    away_goals: np.ndarray
    home_xg: np.ndarray
    away_xg: np.ndarray
    home_flag: np.ndarray     # (N,) 1=Heimrecht (nicht neutral)
    is_intl: np.ndarray       # (N,) 1=Länderspiel
    date: np.ndarray          # (N,) datetime64
    home_team: np.ndarray     # (N,) Teamname (für fairen DC-Vergleich)
    away_team: np.ndarray
    vocab: PlayerVocab


@dataclass
class _MatchRecord:
    """Quellen-unabhängige Spiel-Repräsentation für die Tensor-Erzeugung."""
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    neutral: bool
    is_intl: bool
    date: pd.Timestamp
    home_starters: pd.DataFrame   # Spalten: pid, position
    away_starters: pd.DataFrame
    home_xg: float
    away_xg: float


def _starters_by_key(lineups: pd.DataFrame, key: str) -> dict:
    """Vorgruppierte Starter je (match_key, team) — vermeidet O(N·M)-Filtern."""
    lu = lineups[lineups["is_starter"].astype(bool)]
    return {k: g for k, g in lu.groupby([key, "team"])}


def _statsbomb_records(players_unused=None) -> tuple[list[_MatchRecord], set[str]]:
    base = config.PROCESSED_DIR
    if not (base / "statsbomb_matches.parquet").exists():
        return [], set()
    lineups = pd.read_parquet(base / "statsbomb_lineups.parquet").copy()
    matches = pd.read_parquet(base / "statsbomb_matches.parquet")
    xg = pd.read_parquet(base / "statsbomb_xg.parquet")
    lineups["pid"] = [_player_canonical_id(n, c)
                      for n, c in zip(lineups["player_name"], lineups["country"])]
    grp = _starters_by_key(lineups, "match_id")
    team_xg = xg.groupby(["match_id", "team"])["xg"].sum().to_dict()
    intl = {"FIFA World Cup", "UEFA Euro", "Copa America", "African Cup of Nations"}
    recs, pids = [], set(lineups["pid"])
    for m in matches.itertuples(index=False):
        hs, as_ = grp.get((m.match_id, m.home_team)), grp.get((m.match_id, m.away_team))
        if hs is None or as_ is None:
            continue
        recs.append(_MatchRecord(
            m.home_team, m.away_team, int(m.home_score), int(m.away_score), bool(m.neutral),
            m.competition in intl, pd.Timestamp(m.match_date), hs[["pid", "position"]],
            as_[["pid", "position"]], float(team_xg.get((m.match_id, m.home_team), np.nan)),
            float(team_xg.get((m.match_id, m.away_team), np.nan))))
    return recs, pids


def _espn_records() -> tuple[list[_MatchRecord], set[str]]:
    base = config.PROCESSED_DIR
    if not (base / "espn_matches.parquet").exists():
        return [], set()
    lineups = pd.read_parquet(base / "espn_lineups.parquet").copy()
    matches = pd.read_parquet(base / "espn_matches.parquet")
    # Länderspiel: Spieler-Nation = das (nationale) Team.
    lineups["pid"] = [_player_canonical_id(n, t)
                      for n, t in zip(lineups["player_name"], lineups["team"])]
    grp = _starters_by_key(lineups, "event_id")
    recs, pids = [], set(lineups["pid"])
    for m in matches.itertuples(index=False):
        hs, as_ = grp.get((m.event_id, m.home_team)), grp.get((m.event_id, m.away_team))
        if hs is None or as_ is None:
            continue
        recs.append(_MatchRecord(
            m.home_team, m.away_team, int(m.home_score), int(m.away_score), bool(m.neutral),
            True, pd.Timestamp(m.date), hs[["pid", "position"]], as_[["pid", "position"]],
            np.nan, np.nan))
    return recs, pids


def _team_arrays(starters: pd.DataFrame, vocab: PlayerVocab, year: int):
    idx = np.zeros(MAX_PLAYERS, dtype=np.int64)
    num = np.zeros((MAX_PLAYERS, NUM_FEATURES), dtype=np.float32)
    msk = np.zeros(MAX_PLAYERS, dtype=np.float32)
    for k, r in enumerate(starters.itertuples(index=False)):
        if k >= MAX_PLAYERS:
            break
        idx[k] = vocab.index(r.pid)
        num[k] = _numeric_features(r.pid, vocab, year, r.position)
        msk[k] = 1.0
    return idx, num, msk


def build_training_data() -> TrainingData:
    players = pd.read_parquet(config.PROCESSED_DIR / "players.parquet")
    sb_recs, sb_pids = _statsbomb_records()
    espn_recs, espn_pids = _espn_records()
    records = sb_recs + espn_recs
    vocab = build_vocab(players, sb_pids | espn_pids)

    H_idx, A_idx, H_num, A_num, H_msk, A_msk = ([] for _ in range(6))
    hg, ag, hxg, axg, hflag, isintl, dates, hname, aname = ([] for _ in range(9))
    for r in records:
        year = r.date.year
        hi, hn, hm = _team_arrays(r.home_starters, vocab, year)
        ai, an, am = _team_arrays(r.away_starters, vocab, year)
        if hm.sum() < 7 or am.sum() < 7:   # zu unvollständige Aufstellung überspringen
            continue
        H_idx.append(hi); H_num.append(hn); H_msk.append(hm)
        A_idx.append(ai); A_num.append(an); A_msk.append(am)
        hg.append(r.home_score); ag.append(r.away_score)
        hxg.append(r.home_xg); axg.append(r.away_xg)
        hflag.append(0.0 if r.neutral else 1.0)
        isintl.append(1.0 if r.is_intl else 0.0)
        dates.append(np.datetime64(r.date))
        hname.append(r.home_team); aname.append(r.away_team)

    return TrainingData(
        home_idx=np.array(H_idx), away_idx=np.array(A_idx),
        home_num=np.array(H_num), away_num=np.array(A_num),
        home_mask=np.array(H_msk), away_mask=np.array(A_msk),
        home_goals=np.array(hg, dtype=np.float32), away_goals=np.array(ag, dtype=np.float32),
        home_xg=np.array(hxg, dtype=np.float32), away_xg=np.array(axg, dtype=np.float32),
        home_flag=np.array(hflag, dtype=np.float32), is_intl=np.array(isintl, dtype=np.float32),
        date=np.array(dates), home_team=np.array(hname), away_team=np.array(aname), vocab=vocab,
    )
