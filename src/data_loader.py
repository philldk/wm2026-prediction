import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"

# Kaggle-Datensatz: https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017
# Datei: results.csv  (Spalten: date, home_team, away_team, home_score, away_score, tournament, neutral)


def load_matches(filepath: str | Path | None = None) -> pd.DataFrame:
    path = Path(filepath) if filepath else DATA_DIR / "results.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Datei nicht gefunden: {path}\n"
            "Bitte lade 'results.csv' von Kaggle herunter und lege sie in data/raw/ ab.\n"
            "URL: https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017"
        )
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df = df.dropna(subset=["home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    return df.sort_values("date").reset_index(drop=True)


def filter_matches(df: pd.DataFrame, from_year: int = 2000) -> pd.DataFrame:
    """Nur Spiele ab einem bestimmten Jahr behalten."""
    return df[df["date"].dt.year >= from_year].reset_index(drop=True)


def compute_elo(df: pd.DataFrame, k_base: float = 30.0, initial: float = 1500.0) -> dict[str, float]:
    """
    Berechnet ELO-Ratings für alle Teams basierend auf dem Match-Verlauf.
    K-Faktor variiert je nach Turnier-Wichtigkeit.
    """
    TOURNAMENT_K = {
        "FIFA World Cup": 60,
        "Confederations Cup": 50,
        "AFC Asian Cup": 45,
        "African Cup of Nations": 45,
        "UEFA Euro": 50,
        "Copa América": 50,
        "CONCACAF Gold Cup": 45,
    }

    elo: dict[str, float] = {}

    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]
        h_score, a_score = row["home_score"], row["away_score"]

        r_h = elo.get(home, initial)
        r_a = elo.get(away, initial)

        exp_h = 1.0 / (1.0 + 10 ** ((r_a - r_h) / 400.0))
        exp_a = 1.0 - exp_h

        if h_score > a_score:
            s_h, s_a = 1.0, 0.0
        elif h_score == a_score:
            s_h, s_a = 0.5, 0.5
        else:
            s_h, s_a = 0.0, 1.0

        k = TOURNAMENT_K.get(row.get("tournament", ""), k_base)

        elo[home] = r_h + k * (s_h - exp_h)
        elo[away] = r_a + k * (s_a - exp_a)

    return elo
