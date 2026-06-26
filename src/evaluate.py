"""
Schritt G (Konzept §6): zeitbasierte Validierung — Dixon-Coles vs. ELO-Baseline.

**Zeitbasierter Split (NIE zufällig — sonst Datenleck):** Modelle sehen nur Spiele VOR
dem Testfenster. Die ELO-Baseline nutzt das **vor-Anpfiff**-ELO (`elo_history`), Dixon-Coles
wird auf den Trainingsspielen gefittet (Referenzdatum = Testbeginn) — beide leakage-frei.

Metriken (Konzept §6): RPS (primär), Log-Loss, Brier, Accuracy, Poisson-Devianz.

CLI:
    python -m src.evaluate                       # Default: Test 2024-01-01 .. 2026
    python -m src.evaluate --test-start 2022-01-01 --test-end 2024-01-01
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from src import config, metrics
from src.match_predictor import EloGoalModel, calibrate_elo_goal_model, _clamp
from src.models.dixon_coles import fit_dixon_coles

MAX_GOALS = 10
_FACT = np.array([math.factorial(k) for k in range(MAX_GOALS + 1)], dtype=float)


def _poisson_pmf(lam: np.ndarray) -> np.ndarray:
    """(N, MAX_GOALS+1) Poisson-pmf-Matrix."""
    gx = np.arange(MAX_GOALS + 1)
    lam = lam[:, None]
    return np.exp(-lam) * lam**gx / _FACT


def _independent_outcome_probs(lam_h: np.ndarray, lam_a: np.ndarray) -> np.ndarray:
    """Outcome-Wahrscheinlichkeiten (N,3) aus unabhängigen Poisson-Raten."""
    ph, pa = _poisson_pmf(lam_h), _poisson_pmf(lam_a)
    g = MAX_GOALS + 1
    idx = np.arange(g)
    mask_home = (idx[:, None] > idx[None, :]).astype(float)
    mask_away = (idx[:, None] < idx[None, :]).astype(float)
    home = np.einsum("ni,ij,nj->n", ph, mask_home, pa)
    away = np.einsum("ni,ij,nj->n", ph, mask_away, pa)
    draw = np.einsum("ni,i,ni->n", ph, np.ones(g), pa)  # Σ ph_i·pa_i
    probs = np.stack([home, draw, away], axis=1)
    return probs / probs.sum(axis=1, keepdims=True)


def _elo_lambdas(test: pd.DataFrame, gm: EloGoalModel) -> tuple[np.ndarray, np.ndarray]:
    elo_diff = (test["home_elo_pre"] - test["away_elo_pre"]).to_numpy(dtype=float)
    home_flag = (~test["neutral"].astype(bool)).to_numpy(dtype=float)
    delta = gm.beta * elo_diff + gm.home_effect * home_flag
    lam_h = np.clip((gm.mu_total + delta) / 2.0, 0.2, 6.0)
    lam_a = np.clip((gm.mu_total - delta) / 2.0, 0.2, 6.0)
    return lam_h, lam_a


def _dc_lambdas_and_probs(test: pd.DataFrame, model) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lam_h = np.empty(len(test)); lam_a = np.empty(len(test)); probs = np.empty((len(test), 3))
    for i, row in enumerate(test.itertuples(index=False)):
        neutral = bool(row.neutral)
        lh, la = model.rates(row.home_team, row.away_team, neutral=neutral)
        pr = model.outcome_probs(row.home_team, row.away_team, neutral=neutral)
        lam_h[i], lam_a[i] = lh, la
        probs[i] = [pr["home"], pr["draw"], pr["away"]]
    return lam_h, lam_a, probs


def _report(name: str, probs: np.ndarray, outcomes: np.ndarray,
            lam_h: np.ndarray, lam_a: np.ndarray, hg: np.ndarray, ag: np.ndarray) -> dict:
    dev = 0.5 * (metrics.poisson_deviance(lam_h, hg) + metrics.poisson_deviance(lam_a, ag))
    return {
        "model": name,
        "RPS": metrics.ranked_probability_score(probs, outcomes),
        "LogLoss": metrics.log_loss(probs, outcomes),
        "Brier": metrics.brier_score(probs, outcomes),
        "Acc": metrics.accuracy(probs, outcomes),
        "PoisDev": dev,
    }


def run(test_start: str = "2024-01-01", test_end: str = "2027-01-01",
        half_life_days: float = config.DC_HALFLIFE_DAYS) -> pd.DataFrame:
    matches = pd.read_parquet(config.PROCESSED_DIR / "matches.parquet")
    elo_hist = pd.read_parquet(config.PROCESSED_DIR / "elo_history.parquet")

    ts, te = pd.Timestamp(test_start), pd.Timestamp(test_end)
    train = matches[matches["date"] < ts]  # nur Ergebnisse (DC + ELO-Kalibrierung mergen selbst)

    # --- Dixon-Coles (Fit nur auf Train, Referenz = Testbeginn) ---
    dc_model = fit_dixon_coles(train, half_life_days=half_life_days, ref_date=ts, min_matches=8)
    known = set(dc_model.teams)

    # Gemeinsames Testset: vor-Anpfiff-ELO angejoint, beide Teams DC-bekannt → faire Vergleiche.
    test = matches[(matches["date"] >= ts) & (matches["date"] < te)].merge(
        elo_hist[["match_id", "home_elo_pre", "away_elo_pre"]], on="match_id", how="left"
    ).dropna(subset=["home_elo_pre", "away_elo_pre"])
    test = test[test["home_team"].isin(known) & test["away_team"].isin(known)].reset_index(drop=True)

    print("=== Zeitbasierte Validierung ===")
    print(f"  Train: {len(train):,} Spiele (< {ts.date()})  |  Test: {len(test):,} Spiele "
          f"({ts.date()} .. {te.date()}, beide Teams modell-bekannt)")

    hg = test["home_score"].to_numpy(); ag = test["away_score"].to_numpy()
    outcomes = metrics.outcomes_from_goals(hg, ag)

    # --- ELO-Baseline (Kalibrierung nur auf Train, vor-Anpfiff-ELO im Test) ---
    gm = calibrate_elo_goal_model(elo_hist, train)
    elo_lh, elo_la = _elo_lambdas(test, gm)
    elo_probs = _independent_outcome_probs(elo_lh, elo_la)

    # --- Dixon-Coles-Prognosen auf demselben Testset ---
    dc_lh, dc_la, dc_probs = _dc_lambdas_and_probs(test, dc_model)

    # --- naive Basisrate (Train-Anteile) ---
    base = np.bincount(metrics.outcomes_from_goals(
        train["home_score"].to_numpy(), train["away_score"].to_numpy()), minlength=3) / len(train)
    naive_probs = np.tile(base, (len(test), 1))
    half_mu = np.full(len(test), gm.mu_total / 2)

    rows = [
        _report("Naiv (Basisrate)", naive_probs, outcomes, half_mu, half_mu, hg, ag),
        _report("ELO-Baseline", elo_probs, outcomes, elo_lh, elo_la, hg, ag),
        _report("Dixon-Coles", dc_probs, outcomes, dc_lh, dc_la, hg, ag),
    ]
    res = pd.DataFrame(rows).set_index("model")
    pd.set_option("display.width", 120)
    print("\n" + res.round(4).to_string())
    best = res["RPS"].idxmin()
    print(f"\n  Bestes Modell nach RPS: {best}  (RPS={res.loc[best,'RPS']:.4f})")
    print(f"  DC vs ELO: ΔRPS={res.loc['Dixon-Coles','RPS']-res.loc['ELO-Baseline','RPS']:+.4f}, "
          f"ΔLogLoss={res.loc['Dixon-Coles','LogLoss']-res.loc['ELO-Baseline','LogLoss']:+.4f} "
          f"(negativ = DC besser)\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Zeitbasierte Validierung: Dixon-Coles vs. ELO")
    ap.add_argument("--test-start", default="2024-01-01")
    ap.add_argument("--test-end", default="2027-01-01")
    ap.add_argument("--half-life", type=float, default=config.DC_HALFLIFE_DAYS)
    args = ap.parse_args()
    run(args.test_start, args.test_end, args.half_life)


if __name__ == "__main__":
    main()
