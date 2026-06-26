"""
Ingest: Internationale Ergebnisse seit 1872 (scraping-frei).

Quelle: martj42/international_results (GitHub, frei, kein Rate-Limit)
  - results.csv     : date, home_team, away_team, home_score, away_score, tournament, city, country, neutral
  - shootouts.csv   : Elfmeterschießen-Ausgänge
  - goalscorers.csv : Torschützen pro Spiel (Spieler-Signal für Länderspiele!)

Ausgabe (Parquet in data/processed/):
  - matches.parquet       (eine Zeile pro Länderspiel)
  - goalscorers.parquet   (eine Zeile pro Tor)
  - elo_history.parquet   (team, date, elo  — point-in-time)
"""
from __future__ import annotations

import sys
import time
import urllib.request
import urllib.error
import pandas as pd

sys.path.append(str(__import__("pathlib").Path(__file__).parent.parent.parent))
from src import config

BASE_URL = "https://raw.githubusercontent.com/martj42/international_results/master/"
FILES = {
    "results.csv":     config.RAW_DIR / "results.csv",
    "shootouts.csv":   config.RAW_DIR / "shootouts.csv",
    "goalscorers.csv": config.RAW_DIR / "goalscorers.csv",
}

# K-Faktor je Turnier-Wichtigkeit (für ELO)
TOURNAMENT_K = {
    "FIFA World Cup": 60,
    "FIFA World Cup qualification": 40,
    "Confederations Cup": 50,
    "UEFA Euro": 50,
    "UEFA Euro qualification": 38,
    "Copa América": 50,
    "African Cup of Nations": 45,
    "AFC Asian Cup": 45,
    "Gold Cup": 45,
    "UEFA Nations League": 45,
    "Friendly": 20,
}
DEFAULT_K = 30
INITIAL_ELO = 1500.0


def download(force: bool = False) -> None:
    """Lädt die drei CSVs von GitHub (resümierbar: überspringt vorhandene)."""
    for fname, dest in FILES.items():
        if dest.exists() and not force and config.RESUME:
            print(f"  [skip] {fname} bereits vorhanden ({dest})")
            continue
        url = BASE_URL + fname
        for attempt in range(1, config.MAX_RETRIES + 1):
            try:
                print(f"  [download] {url}  (Versuch {attempt})")
                urllib.request.urlretrieve(url, dest)
                break
            except urllib.error.URLError as e:
                print(f"    Fehler: {e}")
                if attempt == config.MAX_RETRIES:
                    raise
                time.sleep(2 * attempt)


def build_matches() -> pd.DataFrame:
    df = pd.read_csv(FILES["results.csv"])
    df["date"] = pd.to_datetime(df["date"])
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df = df.sort_values("date").reset_index(drop=True)
    df["match_id"] = df.index.astype("int64")

    out = config.PROCESSED_DIR / "matches.parquet"
    df.to_parquet(out, index=False)
    print(f"  matches.parquet: {len(df):,} Spiele  ({df['date'].dt.year.min()}–{df['date'].dt.year.max()})")
    return df


def build_goalscorers(matches: pd.DataFrame) -> None:
    df = pd.read_csv(FILES["goalscorers.csv"])
    df["date"] = pd.to_datetime(df["date"])
    out = config.PROCESSED_DIR / "goalscorers.parquet"
    df.to_parquet(out, index=False)
    n_players = df["scorer"].nunique()
    print(f"  goalscorers.parquet: {len(df):,} Tore von {n_players:,} Spielern")


def build_elo_history(matches: pd.DataFrame) -> None:
    """
    Berechnet die ELO-Historie (point-in-time) über alle Spiele.
    Speichert PRO Spiel das ELO BEIDER Teams VOR Anpfiff → leakage-frei für Features.
    """
    elo: dict[str, float] = {}
    rows = []

    for row in matches.itertuples(index=False):
        home, away = row.home_team, row.away_team
        r_h = elo.get(home, INITIAL_ELO)
        r_a = elo.get(away, INITIAL_ELO)

        # ELO VOR dem Spiel festhalten (für leakage-freie Features)
        rows.append((row.match_id, row.date, home, r_h, away, r_a))

        exp_h = 1.0 / (1.0 + 10 ** ((r_a - r_h) / 400.0))
        if row.home_score > row.away_score:
            s_h = 1.0
        elif row.home_score == row.away_score:
            s_h = 0.5
        else:
            s_h = 0.0

        k = TOURNAMENT_K.get(getattr(row, "tournament", ""), DEFAULT_K)
        # Tordifferenz-Gewichtung (stärkerer Sieg → größere Anpassung)
        gd = abs(row.home_score - row.away_score)
        mult = 1.0 + (gd - 1) * 0.15 if gd > 1 else 1.0

        delta = k * mult * (s_h - exp_h)
        elo[home] = r_h + delta
        elo[away] = r_a - delta

    hist = pd.DataFrame(rows, columns=["match_id", "date", "home_team", "home_elo_pre", "away_team", "away_elo_pre"])
    hist.to_parquet(config.PROCESSED_DIR / "elo_history.parquet", index=False)

    # finale ELO-Tabelle (aktueller Stand pro Team)
    final = pd.DataFrame(sorted(elo.items(), key=lambda x: -x[1]), columns=["team", "elo"])
    final.to_parquet(config.PROCESSED_DIR / "elo_current.parquet", index=False)
    top5 = ", ".join(f"{r.team} {r.elo:.0f}" for r in final.head(5).itertuples(index=False))
    print(f"  elo_history.parquet: {len(hist):,} Einträge")
    print(f"  elo_current.parquet: Top-5 -> {top5}")


def run(force_download: bool = False) -> None:
    print("=== Ingest: Internationale Ergebnisse (martj42) ===")
    download(force=force_download)
    matches = build_matches()
    build_goalscorers(matches)
    build_elo_history(matches)
    print("Fertig.\n")


if __name__ == "__main__":
    run(force_download="--force" in sys.argv)
