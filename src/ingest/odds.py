"""
Ingest: freie Buchmacher-Schlussquoten (football-data.co.uk) — Konzept §6.

Direkter CSV-Download (kein Scraping/Cloudflare). Liefert Ergebnisse + Quoten für die
Big-5-Klubligen → Kalibrierungs-Benchmark: erreicht unser Modell Buchmacher-Niveau?
Für Länderspiele gibt es kaum freie Quoten, daher wird (wie im Konzept §6) an Klubspielen
kalibriert.

Ausgabe: `data/processed/odds_matches.parquet` (date, league, teams, Tore, Quoten H/D/A).
"""
from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).parent.parent.parent))
from src import config

BASE = "https://www.football-data.co.uk/mmz4281"
# football-data-Div-Codes der Big 5
DIVISIONS = {"E0": "ENG", "SP1": "ESP", "D1": "GER", "I1": "ITA", "F1": "FRA"}
# Saison-Codes (Startjahr 2-stellig + Endjahr 2-stellig)
SEASONS = ["1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425"]

# bevorzugte Quotenspalten: Schluss (C) vor Eröffnung; Pinnacle/Avg vor Bet365
ODDS_PRIORITY = [
    ("PSCH", "PSCD", "PSCA"),   # Pinnacle Schlussquote (am schärfsten)
    ("AvgCH", "AvgCD", "AvgCA"),  # Marktmittel Schluss
    ("B365CH", "B365CD", "B365CA"),  # Bet365 Schluss
    ("AvgH", "AvgD", "AvgA"),
    ("B365H", "B365D", "B365A"),
]


def _download_csv(div: str, season: str) -> pd.DataFrame | None:
    url = f"{BASE}/{season}/{div}.csv"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            raw = resp.read()
        df = pd.read_csv(io.BytesIO(raw), encoding="latin-1", on_bad_lines="skip")
        return df
    except Exception as e:
        print(f"  [skip] {div} {season}: {type(e).__name__}")
        return None


def _pick_odds(df: pd.DataFrame) -> tuple[str, str, str] | None:
    for cols in ODDS_PRIORITY:
        if all(c in df.columns for c in cols):
            return cols
    return None


def _parse(df: pd.DataFrame, league: str, season: str) -> pd.DataFrame | None:
    need = ["HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    if not all(c in df.columns for c in need):
        return None
    oc = _pick_odds(df)
    if oc is None:
        return None
    out = pd.DataFrame({
        "league": league, "season": season,
        "home_team": df["HomeTeam"], "away_team": df["AwayTeam"],
        "home_goals": pd.to_numeric(df["FTHG"], errors="coerce"),
        "away_goals": pd.to_numeric(df["FTAG"], errors="coerce"),
        "odds_h": pd.to_numeric(df[oc[0]], errors="coerce"),
        "odds_d": pd.to_numeric(df[oc[1]], errors="coerce"),
        "odds_a": pd.to_numeric(df[oc[2]], errors="coerce"),
    })
    if "Date" in df.columns:
        out["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    out["odds_kind"] = oc[0]
    return out.dropna(subset=["home_goals", "away_goals", "odds_h", "odds_d", "odds_a"])


def run() -> pd.DataFrame:
    print("=== Ingest: Buchmacher-Quoten (football-data.co.uk) ===")
    frames = []
    for div, league in DIVISIONS.items():
        for season in SEASONS:
            raw = _download_csv(div, season)
            if raw is None:
                continue
            parsed = _parse(raw, league, season)
            if parsed is not None and len(parsed):
                frames.append(parsed)
    if not frames:
        print("  Keine Quoten geladen.")
        return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True)
    full["home_goals"] = full["home_goals"].astype(int)
    full["away_goals"] = full["away_goals"].astype(int)
    out = config.PROCESSED_DIR / "odds_matches.parquet"
    full.to_parquet(out, index=False)
    print(f"  odds_matches.parquet: {len(full):,} Klubspiele mit Quoten "
          f"({full['league'].nunique()} Ligen, {full['season'].nunique()} Saisons)")
    return full


if __name__ == "__main__":
    run()
