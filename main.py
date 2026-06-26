"""
WM 2026 Score Predictor — Hauptskript
======================================
Schritte:
  1. python main.py train        → Team-Baseline-Modell trainieren (Phase 0)
  2. python main.py simulate     → WM-2026-Turnier (Schritt H, ELO-Baseline-Predictor)
  3. python main.py predict      → WM-2026-Turnier (altes Team-NN, Phase 0)
  4. python main.py match <Team1> <Team2>  → Einzelspiel vorhersagen
"""

import sys
import argparse
import numpy as np
import pandas as pd

from wm2026_groups import WM2026_GROUPS

# Hinweis: Die Phase-0-Module (features/train/predict) ziehen torch & scikit-learn.
# Sie werden bewusst LAZY in den jeweiligen Kommandos importiert, damit der
# leichtgewichtige `simulate`-Pfad (Schritt H) ohne diese schweren Deps läuft.


def cmd_train(args):
    from src.data_loader import load_matches, filter_matches, compute_elo
    from src.features import build_dataset, fit_scaler
    from src.train import train

    print("=== Lade Daten ===")
    df = load_matches()
    df_filtered = filter_matches(df, from_year=2000)
    print(f"Spiele geladen: {len(df)}  |  Ab 2000: {len(df_filtered)}")

    print("\n=== Berechne ELO-Ratings ===")
    elo = compute_elo(df)
    print(f"Teams mit ELO: {len(elo)}")

    print("\n=== Feature Engineering ===")
    X, y, neutral_flags, feature_names = build_dataset(df, elo, from_year=2005)
    print(f"Feature-Matrix: {X.shape}  |  Labels: {y.shape}")

    scaler = fit_scaler(X)
    X_scaled = scaler.transform(X).astype(np.float32)
    print("Scaler gespeichert.")

    print("\n=== Training ===")
    model = train(
        X_scaled, y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    print("\nTraining abgeschlossen!")


def cmd_groups(args):
    """Tor-Einschätzung der WM-2026-Gruppenphase (Dixon-Coles)."""
    from src.forecast import run as run_groups
    run_groups()


def cmd_topshots(args):
    """Torschuss-Ranking: Land mit dem schussstärksten Spieler (FBref-Saisondaten)."""
    from src.shots import run as run_topshots
    run_topshots(season=args.season, metric=args.metric, wc_only=not args.all, top=args.top)


def cmd_predict(args):
    from src.data_loader import load_matches, compute_elo
    from src.train import load_model
    from src.predict import simulate_tournament

    print("=== Lade Daten & Modell ===")
    df  = load_matches()
    elo = compute_elo(df)
    model = load_model()

    n_sim = args.simulations
    print(f"\n=== WM 2026 Turniersimulation ({n_sim:,} Iterationen) ===")
    results = simulate_tournament(model, df, elo, WM2026_GROUPS, n_simulations=n_sim)

    print(f"\n{'Rang':>4}  {'Team':<25}  {'Turniersieger-Wahrscheinlichkeit':>10}")
    print("-" * 50)
    for rank, (team, stats) in enumerate(results.items(), 1):
        bar = "█" * int(stats["win_prob"] * 40)
        print(f"{rank:>4}  {team:<25}  {stats['win_prob']*100:>6.2f}%  {bar}")


def cmd_simulate(args):
    """Schritt H: vollständige WM-2026-MC-Simulation (Dixon-Coles oder ELO-Baseline)."""
    from src.simulate import simulate_tournament as simulate_full, print_results, build_predictor

    predictor = build_predictor(args.model)
    print(f"\n=== WM 2026 Turniersimulation ({args.simulations:,} Durchläufe) ===")
    results = simulate_full(predictor, WM2026_GROUPS, n_simulations=args.simulations, seed=args.seed)
    print_results(results, top=args.top)


def cmd_match(args):
    from src.data_loader import load_matches, compute_elo
    from src.train import load_model
    from src.predict import predict_match

    home, away = args.teams
    df  = load_matches()
    elo = compute_elo(df)
    model = load_model()

    result = predict_match(model, df, elo, home, away, neutral=True)

    print(f"\n{'='*45}")
    print(f"  {home}  vs.  {away}")
    print(f"{'='*45}")
    print(f"  Erwartete Tore:  {result['expected_home_goals']:.2f} : {result['expected_away_goals']:.2f}")
    print(f"  Sieg {home:<15}  {result['prob_home_win']*100:.1f}%")
    print(f"  Unentschieden          {result['prob_draw']*100:.1f}%")
    print(f"  Sieg {away:<15}  {result['prob_away_win']*100:.1f}%")
    print(f"{'='*45}\n")


def main():
    parser = argparse.ArgumentParser(description="WM 2026 ML Score Predictor")
    sub = parser.add_subparsers(dest="command")

    # train
    p_train = sub.add_parser("train", help="Modell trainieren")
    p_train.add_argument("--epochs",     type=int,   default=150)
    p_train.add_argument("--batch-size", type=int,   default=256)
    p_train.add_argument("--lr",         type=float, default=1e-3)

    # simulate (Schritt H — Dixon-Coles / ELO)
    p_sim = sub.add_parser("simulate", help="WM 2026 Turniersimulation (Dixon-Coles/ELO, Schritt H)")
    p_sim.add_argument("--simulations", type=int, default=10_000)
    p_sim.add_argument("--model", choices=["elo", "dc", "blend"], default="blend")
    p_sim.add_argument("--seed", type=int, default=None)
    p_sim.add_argument("--top", type=int, default=24)

    # groups (Gruppenphasen-Tor-Prognose)
    sub.add_parser("groups", help="WM 2026 Gruppenphase: Tor-Einschätzung je Spiel (Dixon-Coles)")

    # topshots (Torschuss-Ranking)
    p_shots = sub.add_parser("topshots",
                             help="Land mit dem Spieler mit den meisten Torschüssen (FBref)")
    p_shots.add_argument("--season", default=None, help="z. B. 2025-2026 (Default: aktuellste)")
    p_shots.add_argument("--metric", choices=["sh", "sot"], default="sh")
    p_shots.add_argument("--all", action="store_true", help="alle Nationen statt nur WM-Teams")
    p_shots.add_argument("--top", type=int, default=15)

    # predict (altes Team-NN, Phase 0)
    p_predict = sub.add_parser("predict", help="WM 2026 Turniersimulation (Team-NN, Phase 0)")
    p_predict.add_argument("--simulations", type=int, default=10_000)

    # match
    p_match = sub.add_parser("match", help="Einzelspiel vorhersagen")
    p_match.add_argument("teams", nargs=2, metavar=("TEAM1", "TEAM2"))

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "simulate":
        cmd_simulate(args)
    elif args.command == "groups":
        cmd_groups(args)
    elif args.command == "topshots":
        cmd_topshots(args)
    elif args.command == "predict":
        cmd_predict(args)
    elif args.command == "match":
        cmd_match(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
