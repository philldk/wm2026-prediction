import numpy as np
import torch
import pandas as pd
from scipy.stats import poisson

from .model import ScorePredictorNet, FEATURE_DIM
from .features import get_team_features, load_scaler


def predict_match(
    model: ScorePredictorNet,
    df: pd.DataFrame,
    elo: dict[str, float],
    home_team: str,
    away_team: str,
    neutral: bool = True,
    as_of_date: pd.Timestamp | None = None,
    device: str = "cpu",
) -> dict:
    """
    Gibt erwartete Tore (Poisson-Lambda) und Win-/Draw-Wahrscheinlichkeiten zurück.
    """
    if as_of_date is None:
        as_of_date = pd.Timestamp.now()

    h_feat = get_team_features(df, elo, home_team, as_of_date, is_home=True,  neutral=neutral)
    a_feat = get_team_features(df, elo, away_team, as_of_date, is_home=False, neutral=neutral)

    if h_feat is None or a_feat is None:
        missing = home_team if h_feat is None else away_team
        raise ValueError(f"Keine historischen Daten für Team: {missing}")

    scaler = load_scaler()
    combined = np.concatenate([h_feat, a_feat])[np.newaxis, :]
    combined_scaled = scaler.transform(combined).astype(np.float32)

    h_scaled = combined_scaled[:, :FEATURE_DIM]
    a_scaled = combined_scaled[:, FEATURE_DIM:]
    n_flag   = np.array([float(neutral)], dtype=np.float32)

    model.eval()
    with torch.no_grad():
        lam_h, lam_a = model(
            torch.tensor(h_scaled).to(device),
            torch.tensor(a_scaled).to(device),
            torch.tensor(n_flag).to(device),
        )
    lam_h = lam_h.item()
    lam_a = lam_a.item()

    probs = _outcome_probs(lam_h, lam_a)

    return {
        "home_team":   home_team,
        "away_team":   away_team,
        "lambda_home": lam_h,
        "lambda_away": lam_a,
        "expected_home_goals": round(lam_h, 2),
        "expected_away_goals": round(lam_a, 2),
        "prob_home_win": probs["home"],
        "prob_draw":     probs["draw"],
        "prob_away_win": probs["away"],
    }


def _outcome_probs(lam_h: float, lam_a: float, max_goals: int = 10) -> dict:
    """Berechnet Sieg/Unentschieden/Niederlage aus den Poisson-Lambdas."""
    p_home = p_draw = p_away = 0.0
    for g_h in range(max_goals + 1):
        for g_a in range(max_goals + 1):
            p = poisson.pmf(g_h, lam_h) * poisson.pmf(g_a, lam_a)
            if g_h > g_a:
                p_home += p
            elif g_h == g_a:
                p_draw += p
            else:
                p_away += p
    total = p_home + p_draw + p_away
    return {
        "home": round(p_home / total, 4),
        "draw": round(p_draw / total, 4),
        "away": round(p_away / total, 4),
    }


def simulate_match(lam_h: float, lam_a: float) -> tuple[int, int]:
    """Einzelne Monte-Carlo-Simulation: zieht Tore aus Poisson-Verteilung."""
    return (
        np.random.poisson(lam_h),
        np.random.poisson(lam_a),
    )


def simulate_tournament(
    model: ScorePredictorNet,
    df: pd.DataFrame,
    elo: dict[str, float],
    groups: dict[str, list[str]],
    n_simulations: int = 10_000,
    device: str = "cpu",
) -> dict[str, dict]:
    """
    Monte-Carlo-Simulation des gesamten WM-Turniers.
    Gibt Gewinnwahrscheinlichkeiten pro Team zurück.
    """
    champion_count: dict[str, int] = {}

    for sim in range(n_simulations):
        _run_tournament(model, df, elo, groups, champion_count, device)

    total = n_simulations
    return {
        team: {"win_prob": count / total}
        for team, count in sorted(champion_count.items(), key=lambda x: -x[1])
    }


def _run_tournament(model, df, elo, groups, champion_count, device):
    as_of = pd.Timestamp.now()

    # --- Gruppenphase ---
    group_standings: dict[str, list] = {}

    for group_name, teams in groups.items():
        points   = {t: 0   for t in teams}
        gf       = {t: 0.0 for t in teams}
        ga       = {t: 0.0 for t in teams}

        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                home, away = teams[i], teams[j]
                try:
                    result = predict_match(model, df, elo, home, away, neutral=True, as_of_date=as_of, device=device)
                    gh, ga_ = simulate_match(result["lambda_home"], result["lambda_away"])
                except ValueError:
                    gh, ga_ = 1, 1

                gf[home] += gh; ga[home] += ga_
                gf[away] += ga_; ga[away] += gh

                if gh > ga_:
                    points[home] += 3
                elif gh == ga_:
                    points[home] += 1; points[away] += 1
                else:
                    points[away] += 3

        # Sortierung: Punkte → Tordifferenz → Tore
        ranked = sorted(
            teams,
            key=lambda t: (points[t], gf[t] - ga[t], gf[t]),
            reverse=True,
        )
        group_standings[group_name] = ranked

    # Top 2 aus jeder Gruppe + 8 beste Drittplatzierte (WM 2026 Format)
    advancers = []
    third_place = []
    for group_name, ranked in group_standings.items():
        advancers.extend(ranked[:2])
        if len(ranked) > 2:
            third_place.append(ranked[2])

    # 8 beste Drittplatzierte (vereinfacht: zufällig bei Simulation)
    np.random.shuffle(third_place)
    advancers.extend(third_place[:8])

    # --- Knockout (Round of 32 → Final) ---
    bracket = advancers[:]
    np.random.shuffle(bracket)

    while len(bracket) > 1:
        next_round = []
        for i in range(0, len(bracket), 2):
            if i + 1 >= len(bracket):
                next_round.append(bracket[i])
                continue
            home, away = bracket[i], bracket[i + 1]
            try:
                result = predict_match(model, df, elo, home, away, neutral=True, as_of_date=as_of, device=device)
                gh, ga_ = simulate_match(result["lambda_home"], result["lambda_away"])
                # Verlängerung/Elfmeter bei Unentschieden (vereinfacht: Münzwurf gewichtet nach Wahrscheinlichkeit)
                if gh == ga_:
                    winner = home if np.random.random() < result["prob_home_win"] / (result["prob_home_win"] + result["prob_away_win"] + 1e-9) else away
                else:
                    winner = home if gh > ga_ else away
            except ValueError:
                winner = home
            next_round.append(winner)
        bracket = next_round

    if bracket:
        champion = bracket[0]
        champion_count[champion] = champion_count.get(champion, 0) + 1
