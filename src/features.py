import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
N_RECENT = 10   # Letzte N Spiele für Rolling-Features
N_SHORT  = 5    # Letzte N Spiele für Kurzzeit-Form


def _team_stats(df: pd.DataFrame, team: str, as_of_date: pd.Timestamp) -> dict:
    """Rollierende Statistiken eines Teams vor einem bestimmten Datum."""
    mask = (
        ((df["home_team"] == team) | (df["away_team"] == team)) &
        (df["date"] < as_of_date)
    )
    matches = df[mask].sort_values("date").tail(N_RECENT)

    if len(matches) == 0:
        return None

    home_m = matches["home_team"] == team
    scored    = np.where(home_m, matches["home_score"], matches["away_score"]).astype(float)
    conceded  = np.where(home_m, matches["away_score"], matches["home_score"]).astype(float)
    n = len(matches)

    wins   = int((scored > conceded).sum())
    draws  = int((scored == conceded).sum())
    losses = int((scored < conceded).sum())

    recent_scored   = scored[-N_SHORT:].mean()   if n >= N_SHORT else scored.mean()
    recent_conceded = conceded[-N_SHORT:].mean()  if n >= N_SHORT else conceded.mean()

    return {
        "avg_scored":       scored.mean(),
        "avg_conceded":     conceded.mean(),
        "recent_scored":    recent_scored,
        "recent_conceded":  recent_conceded,
        "win_rate":         wins / n,
        "draw_rate":        draws / n,
        "loss_rate":        losses / n,
        "n_matches":        float(n),
    }


def build_dataset(
    df: pd.DataFrame,
    elo: dict[str, float],
    from_year: int = 2005,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Erstellt Feature-Matrix X und Label-Matrix y für alle Spiele ab from_year.

    X shape: (N, 2 * n_features)  — Features für Home-Team + Away-Team
    y shape: (N, 2)               — [home_goals, away_goals]
    """
    records = []
    filtered = df[df["date"].dt.year >= from_year]
    default_elo = 1500.0

    for _, row in filtered.iterrows():
        home, away = row["home_team"], row["away_team"]
        date = row["date"]

        h_stats = _team_stats(df, home, date)
        a_stats = _team_stats(df, away, date)

        if h_stats is None or a_stats is None:
            continue

        def to_vec(stats, elo_val, is_home, neutral):
            return [
                stats["avg_scored"],
                stats["avg_conceded"],
                stats["recent_scored"],
                stats["recent_conceded"],
                stats["win_rate"],
                stats["draw_rate"],
                stats["loss_rate"],
                stats["n_matches"],
                elo_val / 2000.0,       # normalisiert
                float(is_home),
                float(neutral),
            ]

        neutral = float(row.get("neutral", False))
        h_vec = to_vec(h_stats, elo.get(home, default_elo), is_home=True,  neutral=neutral)
        a_vec = to_vec(a_stats, elo.get(away, default_elo), is_home=False, neutral=neutral)

        records.append({
            "features": h_vec + a_vec,
            "neutral": neutral,
            "home_goals": row["home_score"],
            "away_goals": row["away_score"],
        })

    feature_names = [
        "avg_scored", "avg_conceded", "recent_scored", "recent_conceded",
        "win_rate", "draw_rate", "loss_rate", "n_matches", "elo", "is_home", "neutral"
    ]
    X = np.array([r["features"] for r in records], dtype=np.float32)
    y = np.array([[r["home_goals"], r["away_goals"]] for r in records], dtype=np.float32)
    neutral_flags = np.array([r["neutral"] for r in records], dtype=np.float32)

    return X, y, neutral_flags, feature_names


def fit_scaler(X: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    return scaler


def load_scaler() -> StandardScaler:
    with open(PROCESSED_DIR / "scaler.pkl", "rb") as f:
        return pickle.load(f)


def get_team_features(
    df: pd.DataFrame,
    elo: dict[str, float],
    team: str,
    as_of_date: pd.Timestamp,
    is_home: bool,
    neutral: bool,
) -> np.ndarray | None:
    stats = _team_stats(df, team, as_of_date)
    if stats is None:
        return None
    default_elo = 1500.0
    vec = [
        stats["avg_scored"],
        stats["avg_conceded"],
        stats["recent_scored"],
        stats["recent_conceded"],
        stats["win_rate"],
        stats["draw_rate"],
        stats["loss_rate"],
        stats["n_matches"],
        elo.get(team, default_elo) / 2000.0,
        float(is_home),
        float(neutral),
    ]
    return np.array(vec, dtype=np.float32)
