"""
Kalibrierung gegen Buchmacher-Schlussquoten (Konzept §6 + §10).

Der echte Realitätscheck: Wie nah kommt unser Dixon-Coles-Modell an die
Pinnacle-Schlussquote (den schärfsten freien Markt)? Buchmacher-Niveau ≈ praktische
Obergrenze — „gut" heißt laut Konzept: die Schlussquote treffen oder knapp schlagen.

Vorgehen (zeitbasiert, leakage-frei, je Liga):
  - Dixon-Coles auf frühen Saisons fitten, späte Saisons vorhersagen.
  - Buchmacher-Quoten → implizite Wahrscheinlichkeiten (Overround entfernt).
  - RPS/Log-Loss unseres Modells vs. Buchmacher auf denselben Spielen.
  - Reliability-Check (Vorhersage-Bins vs. empirische Häufigkeit).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, metrics
from src.evaluate import _dc_lambdas_and_probs
from src.models.dixon_coles import fit_dixon_coles

TRAIN_SEASONS = ["1516", "1617", "1718", "1819", "1920", "2021", "2122"]
TEST_SEASONS = ["2223", "2324", "2425"]


def _implied_probs(df: pd.DataFrame) -> np.ndarray:
    """Quoten → implizite Wahrscheinlichkeiten, Overround normalisiert."""
    raw = np.stack([1 / df["odds_h"], 1 / df["odds_d"], 1 / df["odds_a"]], axis=1)
    return raw / raw.sum(axis=1, keepdims=True)


def _as_matches(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={"home_goals": "home_score", "away_goals": "away_score"}).copy()
    out["neutral"] = False
    out["match_id"] = np.arange(len(out))
    if "date" not in out or out["date"].isna().all():
        out["date"] = pd.Timestamp("2000-01-01")
    return out


def _reliability(probs_home: np.ndarray, home_win: np.ndarray, bins: int = 10) -> str:
    edges = np.linspace(0, 1, bins + 1)
    lines = []
    for i in range(bins):
        m = (probs_home >= edges[i]) & (probs_home < edges[i + 1])
        if m.sum() >= 20:
            lines.append(f"    [{edges[i]:.1f},{edges[i+1]:.1f}) n={m.sum():4d}  "
                         f"vorhergesagt={probs_home[m].mean():.3f}  beobachtet={home_win[m].mean():.3f}")
    return "\n".join(lines)


def run() -> pd.DataFrame:
    odds = pd.read_parquet(config.PROCESSED_DIR / "odds_matches.parquet")
    rows = []
    all_model, all_book, all_oc = [], [], []

    for league in sorted(odds["league"].unique()):
        lg = odds[odds["league"] == league]
        train = _as_matches(lg[lg["season"].isin(TRAIN_SEASONS)])
        test = lg[lg["season"].isin(TEST_SEASONS)].reset_index(drop=True)
        if len(train) < 500 or len(test) < 200:
            continue
        dc = fit_dixon_coles(train, ref_date=pd.Timestamp("2022-08-01"), min_matches=8)
        known = set(dc.teams)
        test = test[test["home_team"].isin(known) & test["away_team"].isin(known)].reset_index(drop=True)

        _, _, p_model = _dc_lambdas_and_probs(_as_matches(test), dc)
        p_book = _implied_probs(test)
        oc = metrics.outcomes_from_goals(test["home_goals"].to_numpy(), test["away_goals"].to_numpy())

        rows.append({
            "league": league, "n": len(test),
            "RPS_model": metrics.ranked_probability_score(p_model, oc),
            "RPS_book": metrics.ranked_probability_score(p_book, oc),
            "LL_model": metrics.log_loss(p_model, oc),
            "LL_book": metrics.log_loss(p_book, oc),
            "Acc_model": metrics.accuracy(p_model, oc),
            "Acc_book": metrics.accuracy(p_book, oc),
        })
        all_model.append(p_model); all_book.append(p_book); all_oc.append(oc)

    res = pd.DataFrame(rows).set_index("league")
    # Gesamt
    pm = np.vstack(all_model); pb = np.vstack(all_book); oc = np.concatenate(all_oc)
    res.loc["GESAMT"] = {
        "n": len(oc),
        "RPS_model": metrics.ranked_probability_score(pm, oc),
        "RPS_book": metrics.ranked_probability_score(pb, oc),
        "LL_model": metrics.log_loss(pm, oc), "LL_book": metrics.log_loss(pb, oc),
        "Acc_model": metrics.accuracy(pm, oc), "Acc_book": metrics.accuracy(pb, oc),
    }

    print("=== Modell vs. Pinnacle-Schlussquote (Klub, Test 2022–2025) ===")
    print(res.round(4).to_string())
    gap = res.loc["GESAMT", "RPS_model"] - res.loc["GESAMT", "RPS_book"]
    print(f"\n  RPS-Abstand zum Buchmacher: {gap:+.4f}  "
          f"({'Modell schlechter' if gap > 0 else 'Modell besser/gleich'})")
    print(f"  → Buchmacher-RPS {res.loc['GESAMT','RPS_book']:.4f} ist die praktische Untergrenze; "
          f"unser Modell {res.loc['GESAMT','RPS_model']:.4f}.")
    print("\n  Reliability unseres Modells (Heimsieg):")
    print(_reliability(pm[:, 0], (oc == 0).astype(float)))
    return res


if __name__ == "__main__":
    run()
