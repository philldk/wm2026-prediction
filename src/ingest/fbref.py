"""
Ingest: FBref Spieler-Statistiken via soccerdata.

Primär: Spieler-SAISON-Statistiken (machbar — wenige Requests pro Liga/Saison/Typ).
        Diese speisen die Spielerbewertung (Stufe 1 des Modells).
Optional: Spiel-Aufstellungen (read_lineup) — ein Request PRO Spiel, daher langsam;
          separater, resümierbarer Deep-Scrape (scrape_lineups).

Design für free-only:
  - gentle Rate-Limit (soccerdata-intern + zusätzliche Pause)
  - lokaler Cache (SOCCERDATA_DIR = data/cache)
  - RESÜMIERBAR: jede (Liga, Saison, Typ)-Kombination als eigene Parquet-Datei;
    vorhandene werden übersprungen → tagelanger Lauf übersteht IP-Blocks.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Cache-Verzeichnis VOR dem soccerdata-Import setzen
_ROOT = Path(__file__).parent.parent.parent
os.environ.setdefault("SOCCERDATA_DIR", str(_ROOT / "data" / "cache"))
sys.path.append(str(_ROOT))

import pandas as pd
import soccerdata as sd
from src import config

FBREF_RAW = config.RAW_DIR / "fbref"
PLAYER_SEASON_DIR = FBREF_RAW / "player_season"
SCHEDULE_DIR      = FBREF_RAW / "schedule"
LINEUP_DIR        = FBREF_RAW / "lineup"
for _d in (PLAYER_SEASON_DIR, SCHEDULE_DIR, LINEUP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Statistik-Typen für read_player_season_stats.
# ⚠️ soccerdata 1.9 unterstützt auf SAISON-Ebene NUR diese 5 (Validierung in
#    FBref.read_player_season_stats). Die reicheren Tabellen (passing, defense,
#    possession, goal_shot_creation, keeper_adv) gibt es nur auf MATCH-Ebene
#    (read_player_match_stats — 1 Request/Spiel, für "breit" nicht praktikabel).
#    → Defensiv-/Possession-Signal kommt aus StatsBomb-Events (src/ingest/statsbomb.py).
PLAYER_STAT_TYPES = [
    "standard", "shooting", "playing_time", "misc", "keeper",
]


def _safe(name: str) -> str:
    return name.replace(" ", "_").replace("/", "-").replace("'", "")


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """MultiIndex-Spalten → flache String-Namen (Parquet-kompatibel)."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [
            "_".join(str(p) for p in col if p and not str(p).startswith("Unnamed")).strip("_")
            for col in df.columns
        ]
    df = df.reset_index()  # MultiIndex der Zeilen (league/season/team/player) in Spalten
    return df


def _club_seasons() -> list[str]:
    """Klub-Saisons im FBref-Format 'YYYY-YYYY'."""
    return [f"{y}-{y+1}" for y in range(config.SEASON_START, config.SEASON_END)]


# Internationale Turnier-Jahrgänge (FBref-Season = Turnierjahr)
INTERNATIONAL_SEASONS = {
    "INT-World Cup":             ["2018", "2022"],
    "INT-European Championship": ["2016", "2020", "2024"],
}


def scrape_player_season_stats(
    leagues: list[str],
    seasons: list[str],
    stat_types: list[str] = PLAYER_STAT_TYPES,
    delay: float = config.REQUEST_DELAY_SECONDS,
) -> None:
    """Lädt Spieler-Saison-Stats; resümierbar pro (Liga, Saison, Typ)."""
    total = len(leagues) * len(seasons) * len(stat_types)
    done = 0
    for league in leagues:
        for season in seasons:
            for stat in stat_types:
                done += 1
                out = PLAYER_SEASON_DIR / f"{_safe(league)}__{season}__{stat}.parquet"
                if out.exists() and config.RESUME:
                    print(f"  [{done}/{total}] skip {out.name}")
                    continue
                try:
                    fb = sd.FBref(leagues=league, seasons=season)
                    df = fb.read_player_season_stats(stat_type=stat)
                    if df is None or len(df) == 0:
                        print(f"  [{done}/{total}] leer: {league} {season} {stat}")
                        continue
                    _flatten_columns(df).to_parquet(out, index=False)
                    print(f"  [{done}/{total}] OK   {out.name}  ({len(df)} Zeilen)")
                except Exception as e:
                    print(f"  [{done}/{total}] FEHLER {league} {season} {stat}: {type(e).__name__}: {e}")
                time.sleep(delay)


def scrape_schedules(leagues: list[str], seasons: list[str], delay: float = config.REQUEST_DELAY_SECONDS) -> None:
    """Spielpläne (Datum, Teams, Ergebnis) — Basis für Lineup-Scrape."""
    for league in leagues:
        for season in seasons:
            out = SCHEDULE_DIR / f"{_safe(league)}__{season}.parquet"
            if out.exists() and config.RESUME:
                print(f"  skip schedule {out.name}")
                continue
            try:
                fb = sd.FBref(leagues=league, seasons=season)
                df = fb.read_schedule()
                _flatten_columns(df).to_parquet(out, index=False)
                print(f"  OK schedule {out.name}  ({len(df)} Spiele)")
            except Exception as e:
                print(f"  FEHLER schedule {league} {season}: {type(e).__name__}: {e}")
            time.sleep(delay)


def consolidate_player_season() -> pd.DataFrame:
    """Fügt alle Einzel-Parquets zu einer breiten Tabelle player_season_stats.parquet zusammen."""
    frames = []
    for f in sorted(PLAYER_SEASON_DIR.glob("*.parquet")):
        part = f.stem.split("__")
        if len(part) != 3:
            continue
        league, season, stat = part
        df = pd.read_parquet(f)
        df["__league"] = league
        df["__season"] = season
        df["__stat_type"] = stat
        frames.append(df)
    if not frames:
        print("  Keine player_season-Parquets gefunden.")
        return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True)
    out = config.PROCESSED_DIR / "player_season_raw.parquet"
    full.to_parquet(out, index=False)
    print(f"  player_season_raw.parquet: {len(full):,} Zeilen aus {len(frames)} Dateien")
    return full


def run_international(delay: float = config.REQUEST_DELAY_SECONDS) -> None:
    """Schneller, machbarer Teil: internationale Turniere (wenige Saisons)."""
    print("=== FBref: Internationale Turniere (Spieler-Saison-Stats) ===")
    for league in config.INTERNATIONAL_COMPS:
        seasons = INTERNATIONAL_SEASONS.get(league, [])
        scrape_player_season_stats([league], seasons, delay=delay)
        scrape_schedules([league], seasons, delay=delay)


def run_clubs(delay: float = config.REQUEST_DELAY_SECONDS) -> None:
    """Großer Teil: Klub-Ligen über viele Saisons (kann lange dauern)."""
    print("=== FBref: Klub-Ligen (Spieler-Saison-Stats) ===")
    seasons = _club_seasons()
    scrape_player_season_stats(config.CLUB_LEAGUES, seasons, delay=delay)


def run_full() -> None:
    run_international()
    run_clubs()
    consolidate_player_season()
    print("FBref-Ingest fertig.\n")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "international"
    if arg == "international":
        run_international(); consolidate_player_season()
    elif arg == "clubs":
        run_clubs(); consolidate_player_season()
    elif arg == "full":
        run_full()
    elif arg == "consolidate":
        consolidate_player_season()
    else:
        print(f"Unbekanntes Argument: {arg}  (international | clubs | full | consolidate)")
