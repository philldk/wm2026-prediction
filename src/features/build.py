"""
Schritt D (Konzept §3): leakage-sichere Match-Feature-Tabelle mit Zeit-Decay.

**Leakage-Regel (hart):** Für jedes Spiel fließen NUR Daten mit ``date < match_date`` ein.
Garantiert durch einen einzigen chronologischen Sweep — Features werden berechnet, BEVOR
das Spiel der Team-Historie hinzugefügt wird.

Pro Team (Heim & Gast), zeit-decay-gewichtet (Halbwertszeit `config.FEATURE_TIME_DECAY_HALFLIFE_DAYS`):
  - `elo_pre`            vor-Anpfiff-ELO (aus elo_history, bereits leakage-frei)
  - `form_attack`        decay-gewichtete erzielte Tore/Spiel
  - `form_defense`       decay-gewichtete kassierte Tore/Spiel
  - `win_rate`           decay-gewichtete Siegquote
  - `experience`         decay-gewichtete Anzahl jüngerer Spiele
  - `days_rest`          Tage seit letztem Spiel (gekappt)
  - `scorer_depth`       SPIELER-PRIOR: # verschiedener Torschützen im letzten Jahr
                         (Angriffs-Tiefe aus goalscorers — leakage-frei via Datum)
  + Kontext: `neutral`

Ausgabe: `data/processed/match_features.parquet` (eine Zeile/Spiel, home_*/away_* + Labels).
Dies ist die Eingabe für ein künftiges feature-basiertes / neuronales Modell. Die echte
XI-Aggregation (DeepSets, §4 Stufe 1) bleibt bis zu breiten Aufstellungsdaten zurückgestellt.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config

MAX_HISTORY = 40                 # jüngste Spiele je Team (ältere ~0 Gewicht)
DEPTH_WINDOW_DAYS = 365          # Fenster für die Torschützen-Tiefe
MAX_REST_DAYS = 180              # days_rest-Kappung
_DEFAULT_ELO = 1500.0


@dataclass
class _TeamHistory:
    """Rollierende, chronologisch gepflegte Historie eines Teams."""
    matches: deque = field(default_factory=lambda: deque(maxlen=MAX_HISTORY))  # (date, gf, ga, won)
    scorer_events: deque = field(default_factory=lambda: deque(maxlen=200))    # (date, frozenset)
    last_date: pd.Timestamp | None = None


def _decay_weight(age_days: float, half_life: float) -> float:
    return math.exp(-math.log(2.0) * max(age_days, 0.0) / half_life)


def _team_features(hist: _TeamHistory, as_of: pd.Timestamp, half_life: float) -> dict:
    if not hist.matches:
        return {"form_attack": np.nan, "form_defense": np.nan, "win_rate": np.nan,
                "experience": 0.0, "days_rest": float(MAX_REST_DAYS), "scorer_depth": 0.0}
    w_sum = gf = ga = wins = 0.0
    for date, scored, conceded, won in hist.matches:
        w = _decay_weight((as_of - date).days, half_life)
        w_sum += w; gf += w * scored; ga += w * conceded; wins += w * won
    scorers = set()
    for date, sc in hist.scorer_events:
        if 0 <= (as_of - date).days <= DEPTH_WINDOW_DAYS:
            scorers |= sc
    rest = (as_of - hist.last_date).days if hist.last_date is not None else MAX_REST_DAYS
    return {
        "form_attack": gf / w_sum,
        "form_defense": ga / w_sum,
        "win_rate": wins / w_sum,
        "experience": w_sum,
        "days_rest": float(min(rest, MAX_REST_DAYS)),
        "scorer_depth": float(len(scorers)),
    }


def _scorer_lookup(goalscorers: pd.DataFrame) -> dict[tuple, frozenset]:
    """(date, team) → Menge der Torschützen (own goals ausgeschlossen)."""
    real = goalscorers[~goalscorers["own_goal"].astype(bool)]
    grouped = real.groupby([real["date"], "team"])["scorer"].agg(lambda s: frozenset(s.dropna()))
    return {(d, t): names for (d, t), names in grouped.items()}


def build_match_features(
    matches: pd.DataFrame,
    elo_history: pd.DataFrame | None = None,
    goalscorers: pd.DataFrame | None = None,
    half_life: float = config.FEATURE_TIME_DECAY_HALFLIFE_DAYS,
) -> pd.DataFrame:
    """Erzeugt die leakage-sichere Feature-Tabelle (ein chronologischer Sweep)."""
    df = matches.dropna(subset=["home_score", "away_score"]).sort_values("date").reset_index(drop=True)

    elo_pre: dict[int, tuple[float, float]] = {}
    if elo_history is not None:
        for r in elo_history.itertuples(index=False):
            elo_pre[r.match_id] = (r.home_elo_pre, r.away_elo_pre)
    scorer_lookup = _scorer_lookup(goalscorers) if goalscorers is not None else {}

    hist: dict[str, _TeamHistory] = {}
    rows = []
    for m in df.itertuples(index=False):
        home, away, date = m.home_team, m.away_team, m.date
        h = hist.setdefault(home, _TeamHistory())
        a = hist.setdefault(away, _TeamHistory())

        hf = _team_features(h, date, half_life)
        af = _team_features(a, date, half_life)
        eh, ea = elo_pre.get(m.match_id, (_DEFAULT_ELO, _DEFAULT_ELO))

        row = {"match_id": m.match_id, "date": date, "home_team": home, "away_team": away,
               "neutral": bool(m.neutral), "home_elo": eh, "away_elo": ea}
        row.update({f"home_{k}": v for k, v in hf.items()})
        row.update({f"away_{k}": v for k, v in af.items()})
        row.update({"home_goals": int(m.home_score), "away_goals": int(m.away_score),
                    "outcome": 0 if m.home_score > m.away_score else (1 if m.home_score == m.away_score else 2)})
        rows.append(row)

        # NACH der Feature-Berechnung Historie aktualisieren (→ kein Leak).
        hw = int(m.home_score > m.away_score); aw = int(m.away_score > m.home_score)
        h.matches.append((date, m.home_score, m.away_score, hw)); h.last_date = date
        a.matches.append((date, m.away_score, m.home_score, aw)); a.last_date = date
        h.scorer_events.append((date, scorer_lookup.get((date, home), frozenset())))
        a.scorer_events.append((date, scorer_lookup.get((date, away), frozenset())))

    return pd.DataFrame(rows)


def run(from_year: int = 2006) -> pd.DataFrame:
    print("=== Schritt D: Feature-Engineering (leakage-sicher, zeit-decay) ===")
    matches = pd.read_parquet(config.PROCESSED_DIR / "matches.parquet")
    elo = pd.read_parquet(config.PROCESSED_DIR / "elo_history.parquet")
    goalscorers = pd.read_parquet(config.PROCESSED_DIR / "goalscorers.parquet")

    feats = build_match_features(matches, elo, goalscorers)
    feats = feats[feats["date"].dt.year >= from_year].reset_index(drop=True)
    out = config.PROCESSED_DIR / "match_features.parquet"
    feats.to_parquet(out, index=False)
    n_feat = sum(c.startswith("home_") for c in feats.columns)
    print(f"  match_features.parquet: {len(feats):,} Spiele × {n_feat} Heim-Features (ab {from_year})")
    print(f"  Spalten: {[c for c in feats.columns if c.startswith(('home_','away_'))][:8]} ...")
    return feats


if __name__ == "__main__":
    run()
