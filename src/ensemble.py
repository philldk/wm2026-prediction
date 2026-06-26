"""
Ensemble + Kalibrierung (Konzept §4 "Ensemble", §6 Kalibrierung).

Kombiniert die breit einsetzbaren Predictors (Dixon-Coles + ELO) zu einer kalibrierten
1X2-Prognose und stimmt alle Hyperparameter **auf einem Validierungsfenster** ab
(zeitbasiert, nie zufällig):

  1. Dixon-Coles-Halbwertszeit  — Grid-Search auf Val (RPS).
  2. Blend-Gewicht w            — p = w·p_DC + (1−w)·p_ELO, Grid auf Val.
  3. Temperatur-Kalibrierung T  — p ∝ p^(1/T), Grid auf Val.

Danach finaler, leakage-freier Test auf dem Holdout. Ziel: an die praktisch erreichbare
Grenze (Buchmacher-Niveau) herankommen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, metrics
from src.evaluate import (_dc_lambdas_and_probs, _elo_lambdas,
                          _independent_outcome_probs)
from src.match_predictor import calibrate_elo_goal_model
from src.models.dixon_coles import fit_dixon_coles

HALF_LIVES = [365, 540, 730, 1095, 1460, 1825, 2555]
FRIENDLY_WEIGHTS = [0.25, 0.5, 0.75, 1.0]
TIER1_BOOSTS = [1.0, 1.5, 2.0]
BLEND_GRID = np.linspace(0.0, 1.0, 21)
TEMP_GRID = np.linspace(0.6, 1.8, 25)


def _load() -> tuple[pd.DataFrame, pd.DataFrame]:
    matches = pd.read_parquet(config.PROCESSED_DIR / "matches.parquet")
    elo = pd.read_parquet(config.PROCESSED_DIR / "elo_history.parquet")
    return matches, elo


def _elo_probs(df: pd.DataFrame, gm) -> np.ndarray:
    lam_h, lam_a = _elo_lambdas(df, gm)
    return _independent_outcome_probs(lam_h, lam_a)


def _temperature(probs: np.ndarray, T: float) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0) ** (1.0 / T)
    return p / p.sum(axis=1, keepdims=True)


def _prep_split(matches, elo, ts, te):
    """Liefert (train_results, test_df_mit_elo) für ein Fenster [ts, te)."""
    train = matches[matches["date"] < ts]
    test = matches[(matches["date"] >= ts) & (matches["date"] < te)].merge(
        elo[["match_id", "home_elo_pre", "away_elo_pre"]], on="match_id", how="left"
    ).dropna(subset=["home_elo_pre", "away_elo_pre"])
    return train, test


def _restrict_known(test, teams):
    return test[test["home_team"].isin(teams) & test["away_team"].isin(teams)].reset_index(drop=True)


def tune_and_evaluate(
    train_end: str = "2022-01-01",
    val_end: str = "2024-01-01",
    test_end: str = "2027-01-01",
) -> pd.DataFrame:
    matches, elo = _load()
    t_train, t_val, t_test = pd.Timestamp(train_end), pd.Timestamp(val_end), pd.Timestamp(test_end)

    # ---------- 1) DC-Hyperparameter auf Val tunen (Halbwertszeit × Importance) ----------
    train = matches[matches["date"] < t_train]
    gm_train = calibrate_elo_goal_model(elo, train)
    _, val = _prep_split(matches, elo, t_train, t_val)

    best_hl, best_fw, best_t1, best_val_rps = None, 1.0, 1.0, np.inf
    for hl in HALF_LIVES:
        for fw in FRIENDLY_WEIGHTS:
            for t1 in TIER1_BOOSTS:
                dc = fit_dixon_coles(train, half_life_days=hl, ref_date=t_train,
                                     min_matches=8, friendly_weight=fw, tier1_boost=t1)
                v = _restrict_known(val, set(dc.teams))
                _, _, p_dc = _dc_lambdas_and_probs(v, dc)
                oc = metrics.outcomes_from_goals(v["home_score"].to_numpy(),
                                                 v["away_score"].to_numpy())
                rps = metrics.ranked_probability_score(p_dc, oc)
                if rps < best_val_rps:
                    best_val_rps, best_hl, best_fw, best_t1 = rps, hl, fw, t1
    print(f"  Beste DC-Hyperparameter (Val): half_life={best_hl}d, friendly_w={best_fw}, "
          f"tier1={best_t1}  (Val-RPS={best_val_rps:.4f})")

    # ---------- 2)+3) Blend-Gewicht w & Temperatur T auf Val ----------
    dc_val = fit_dixon_coles(train, half_life_days=best_hl, ref_date=t_train, min_matches=8,
                             friendly_weight=best_fw, tier1_boost=best_t1)
    v = _restrict_known(val, set(dc_val.teams))
    _, _, p_dc_v = _dc_lambdas_and_probs(v, dc_val)
    p_elo_v = _elo_probs(v, gm_train)
    oc_v = metrics.outcomes_from_goals(v["home_score"].to_numpy(), v["away_score"].to_numpy())

    best = {"w": 1.0, "T": 1.0, "rps": np.inf}
    for w in BLEND_GRID:
        blend = w * p_dc_v + (1 - w) * p_elo_v
        for T in TEMP_GRID:
            rps = metrics.ranked_probability_score(_temperature(blend, T), oc_v)
            if rps < best["rps"]:
                best = {"w": float(w), "T": float(T), "rps": rps}
    print(f"  Bestes Blend (Val): w_DC={best['w']:.2f}, Temperatur={best['T']:.2f}  "
          f"(Val-RPS={best['rps']:.4f})")

    # ---------- Finaler Test (Fit auf alles < Testbeginn = t_val, leakage-frei) ----------
    pre_test = matches[matches["date"] < t_val]
    gm_full = calibrate_elo_goal_model(elo, pre_test)
    dc_full = fit_dixon_coles(pre_test, half_life_days=best_hl, ref_date=t_val, min_matches=8,
                              friendly_weight=best_fw, tier1_boost=best_t1)
    _, test = _prep_split(matches, elo, t_val, t_test)
    test = _restrict_known(test, set(dc_full.teams))
    oc = metrics.outcomes_from_goals(test["home_score"].to_numpy(), test["away_score"].to_numpy())
    hg, ag = test["home_score"].to_numpy(), test["away_score"].to_numpy()

    dc_lh, dc_la, p_dc = _dc_lambdas_and_probs(test, dc_full)
    elo_lh, elo_la = _elo_lambdas(test, gm_full)
    p_elo = _independent_outcome_probs(elo_lh, elo_la)
    p_blend = _temperature(best["w"] * p_dc + (1 - best["w"]) * p_elo, best["T"])

    def report(name, probs):
        return {"model": name, "RPS": metrics.ranked_probability_score(probs, oc),
                "LogLoss": metrics.log_loss(probs, oc), "Brier": metrics.brier_score(probs, oc),
                "Acc": metrics.accuracy(probs, oc)}

    rows = [report("ELO-Baseline", p_elo), report("Dixon-Coles", p_dc),
            report(f"Ensemble (w={best['w']:.2f},T={best['T']:.2f})", p_blend)]
    res = pd.DataFrame(rows).set_index("model")
    print(f"\n=== Finaler Test ({t_val.date()} .. {t_test.date()}, {len(test):,} Spiele) ===")
    print(res.round(4).to_string())
    imp = res.loc["ELO-Baseline", "RPS"] - res.iloc[-1]["RPS"]
    print(f"\n  Ensemble verbessert RPS ggü. ELO-Baseline um {imp:+.4f} "
          f"({100*imp/res.loc['ELO-Baseline','RPS']:+.1f}%)\n")
    return res


if __name__ == "__main__":
    tune_and_evaluate()
