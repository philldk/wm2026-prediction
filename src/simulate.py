"""
Schritt H (Konzept §7): Monte-Carlo-Turniersimulation der WM 2026 (48 Teams).

Ablauf pro Durchlauf:
  1. Gruppenphase: 12 Gruppen à 4, Round-Robin, **offizielle FIFA-Tiebreaker**
     (Punkte → Tordifferenz → Tore → direkter Vergleich → Los).
  2. Achtelfinal-Qualifikation: 12 Gruppensieger + 12 Zweite + **8 beste Gruppendritte**.
  3. K.-o.-Runde: Round of 32 → Finale, gesetztes Bracket nach Gruppenphasen-Leistung,
     Verlängerung + Elfmeterschießen bei Gleichstand.

Aggregiert über N Durchläufe → Wahrscheinlichkeiten je Team und Runde.

Das konkrete Spielmodell steckt hinter dem ``MatchPredictor``-Protokoll
(``src/match_predictor.py``) — standardmäßig der datenkalibrierte ELO-Predictor,
optional später das Spielermodell (Phase 2).

CLI:
    python -m src.simulate --simulations 10000 --seed 42
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from src.match_predictor import MatchPredictor, build_elo_predictor
from wm2026_groups import WM2026_GROUPS

HOST_TEAMS = frozenset({"United States", "Canada", "Mexico"})
N_BEST_THIRDS = 8
KNOCKOUT_STAGES = ["r32", "r16", "qf", "sf", "final"]
EXTRA_TIME_FRACTION = 1.0 / 3.0  # 30 von 90 Minuten


# ----------------------------------------------------------------------------- #
# Gruppenphase
# ----------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Standing:
    """Tabellenplatz eines Teams nach der Gruppenphase."""

    team: str
    group: str
    points: int
    gf: int
    ga: int

    @property
    def gd(self) -> int:
        return self.gf - self.ga

    @property
    def primary_key(self) -> tuple[int, int, int]:
        return (self.points, self.gd, self.gf)


def _simulate_match_goals(
    predictor: MatchPredictor,
    home: str,
    away: str,
    rng: np.random.Generator,
    neutral: bool = True,
) -> tuple[int, int]:
    # Matrix-basierte Predictors (Ensemble) sampeln direkt aus der Ergebnis-Matrix
    # (erhält ρ-Korrektur + Mixtur-Überdispersion); sonst unabhängige Poisson-Tore.
    sample = getattr(predictor, "sample_goals", None)
    if sample is not None:
        return sample(home, away, rng, neutral=neutral)
    lam_h, lam_a = predictor(home, away, neutral)
    return int(rng.poisson(lam_h)), int(rng.poisson(lam_a))


def simulate_group(
    group: str,
    teams: list[str],
    predictor: MatchPredictor,
    rng: np.random.Generator,
) -> list[Standing]:
    """Round-Robin + offizielle Tiebreaker → geordnete Tabelle (Platz 1..4)."""
    points: dict[str, int] = {t: 0 for t in teams}
    gf: dict[str, int] = {t: 0 for t in teams}
    ga: dict[str, int] = {t: 0 for t in teams}
    played: list[tuple[str, str, int, int]] = []

    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            a, b = teams[i], teams[j]
            # Heimvorteil nur für Gastgeber, sonst neutral.
            if a in HOST_TEAMS or b in HOST_TEAMS:
                home, away = (a, b) if a in HOST_TEAMS else (b, a)
                gh, ga_ = _simulate_match_goals(predictor, home, away, rng, neutral=False)
                res = {home: gh, away: ga_}
                g_a, g_b = res[a], res[b]
            else:
                g_a, g_b = _simulate_match_goals(predictor, a, b, rng, neutral=True)

            played.append((a, b, g_a, g_b))
            gf[a] += g_a; ga[a] += g_b
            gf[b] += g_b; ga[b] += g_a
            if g_a > g_b:
                points[a] += 3
            elif g_a < g_b:
                points[b] += 3
            else:
                points[a] += 1; points[b] += 1

    standings = [Standing(t, group, points[t], gf[t], ga[t]) for t in teams]
    return _rank_with_tiebreakers(standings, played, rng)


def _rank_with_tiebreakers(
    standings: list[Standing],
    played: list[tuple[str, str, int, int]],
    rng: np.random.Generator,
) -> list[Standing]:
    """
    Sortiert eine Gruppe nach FIFA-Regeln:
      1. Punkte  2. Tordifferenz  3. Tore  (gesamte Gruppe)
      4. direkter Vergleich (Punkte/TD/Tore nur unter den Punktgleichen)
      5. Losentscheid (hier: Zufall).
    """
    by_team = {s.team: s for s in standings}

    def head_to_head(cluster: list[str]) -> dict[str, tuple[int, int, int]]:
        sub_pts = {t: 0 for t in cluster}
        sub_gf = {t: 0 for t in cluster}
        sub_ga = {t: 0 for t in cluster}
        members = set(cluster)
        for a, b, g_a, g_b in played:
            if a in members and b in members:
                sub_gf[a] += g_a; sub_ga[a] += g_b
                sub_gf[b] += g_b; sub_ga[b] += g_a
                if g_a > g_b:
                    sub_pts[a] += 3
                elif g_a < g_b:
                    sub_pts[b] += 3
                else:
                    sub_pts[a] += 1; sub_pts[b] += 1
        return {t: (sub_pts[t], sub_gf[t] - sub_ga[t], sub_gf[t]) for t in cluster}

    # Primärschlüssel + stabiler Zufalls-Tiebreak für echte Gleichstände.
    salt = {s.team: float(rng.random()) for s in standings}

    def sort_key(team: str) -> tuple:
        s = by_team[team]
        cluster = [o.team for o in standings if o.primary_key == s.primary_key]
        h2h = head_to_head(cluster)[team] if len(cluster) > 1 else (0, 0, 0)
        return (*s.primary_key, *h2h, salt[team])

    ordered_names = sorted(by_team, key=sort_key, reverse=True)
    return [by_team[t] for t in ordered_names]


# ----------------------------------------------------------------------------- #
# Achtelfinal-Qualifikation
# ----------------------------------------------------------------------------- #
def select_qualifiers(
    group_tables: dict[str, list[Standing]],
    rng: np.random.Generator,
) -> tuple[list[Standing], list[Standing], list[Standing]]:
    """→ (Gruppensieger, Gruppenzweite, 8 beste Dritte)."""
    winners = [table[0] for table in group_tables.values()]
    runners = [table[1] for table in group_tables.values()]
    thirds = [table[2] for table in group_tables.values() if len(table) > 2]
    best_thirds = _rank_thirds(thirds, rng)[:N_BEST_THIRDS]
    return winners, runners, best_thirds


def _rank_thirds(thirds: list[Standing], rng: np.random.Generator) -> list[Standing]:
    salt = {s.team: float(rng.random()) for s in thirds}
    return sorted(thirds, key=lambda s: (*s.primary_key, salt[s.team]), reverse=True)


# ----------------------------------------------------------------------------- #
# K.-o.-Bracket
# ----------------------------------------------------------------------------- #
def _seed_positions(n: int) -> list[int]:
    """Standard-Bracket-Reihenfolge (Seed 1 trifft Seed n, Top-Seeds spät)."""
    order = [1]
    while len(order) < n:
        m = len(order) * 2
        order = [v for x in order for v in (x, m + 1 - x)]
    return order


def build_bracket(
    winners: list[Standing],
    runners: list[Standing],
    thirds: list[Standing],
) -> list[Standing]:
    """
    Setzt die 32 Qualifizierten ins Bracket (Gruppensieger > Zweite > Dritte,
    innerhalb der Klasse nach Gruppenphasen-Leistung).

    Hinweis: gesetztes Leistungs-Bracket, nicht die exakte FIFA-Positionsvorlage
    (die zudem von der Dritten-Lookup-Tabelle abhängt). Für die Aggregat-
    Wahrscheinlichkeiten ist die Setzung ausreichend; exakte Vorlage = TODO,
    sobald der echte Draw feststeht.
    """
    seeded = (
        sorted(winners, key=lambda s: s.primary_key, reverse=True)
        + sorted(runners, key=lambda s: s.primary_key, reverse=True)
        + sorted(thirds, key=lambda s: s.primary_key, reverse=True)
    )
    n = len(seeded)
    positions = _seed_positions(n)  # positions[k] = Seed (1-basiert) an Bracket-Slot k
    return [seeded[positions[k] - 1] for k in range(n)]


def simulate_knockout_match(
    predictor: MatchPredictor,
    a: str,
    b: str,
    rng: np.random.Generator,
) -> str:
    """K.-o.-Spiel inkl. Verlängerung + Elfmeterschießen → Gewinnername."""
    lam_a, lam_b = predictor(a, b, neutral=True)
    g_a, g_b = _simulate_match_goals(predictor, a, b, rng, neutral=True)
    if g_a == g_b:  # Verlängerung
        g_a += int(rng.poisson(lam_a * EXTRA_TIME_FRACTION))
        g_b += int(rng.poisson(lam_b * EXTRA_TIME_FRACTION))
    if g_a == g_b:  # Elfmeterschießen ~ Stärkeverhältnis
        return a if rng.random() < lam_a / (lam_a + lam_b) else b
    return a if g_a > g_b else b


def simulate_knockout(
    bracket: list[Standing],
    predictor: MatchPredictor,
    rng: np.random.Generator,
    reached: dict[str, set[str]],
) -> str:
    """Spielt das Bracket aus, verbucht erreichte Runden, gibt den Champion zurück."""
    current = [s.team for s in bracket]
    for stage in KNOCKOUT_STAGES:
        for team in current:
            reached[team].add(stage)
        winners = [
            simulate_knockout_match(predictor, current[i], current[i + 1], rng)
            for i in range(0, len(current), 2)
        ]
        current = winners
    champion = current[0]
    reached[champion].add("title")
    return champion


# ----------------------------------------------------------------------------- #
# Monte-Carlo-Aggregation
# ----------------------------------------------------------------------------- #
def simulate_tournament(
    predictor: MatchPredictor,
    groups: dict[str, list[str]],
    n_simulations: int = 10_000,
    seed: int | None = None,
    progress: bool = True,
) -> dict[str, dict[str, float]]:
    """N Monte-Carlo-Durchläufe → Wahrscheinlichkeiten je Team und Runde."""
    rng = np.random.default_rng(seed)
    all_teams = [t for teams in groups.values() for t in teams]
    group_wins: dict[str, int] = defaultdict(int)
    stage_counts: dict[str, dict[str, int]] = {t: defaultdict(int) for t in all_teams}

    iterator = range(n_simulations)
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Simulationen", unit="sim")
        except ImportError:
            pass

    for _ in iterator:
        group_tables = {
            g: simulate_group(g, teams, predictor, rng) for g, teams in groups.items()
        }
        for table in group_tables.values():
            group_wins[table[0].team] += 1

        winners, runners, thirds = select_qualifiers(group_tables, rng)
        bracket = build_bracket(winners, runners, thirds)
        reached: dict[str, set[str]] = defaultdict(set)
        simulate_knockout(bracket, predictor, rng, reached)
        for team, stages in reached.items():
            for stage in stages:  # enthält bereits "title" für den Champion
                stage_counts[team][stage] += 1

    n = float(n_simulations)
    results = {}
    for team in all_teams:
        sc = stage_counts[team]
        results[team] = {
            "group_win": group_wins[team] / n,
            "qualify": sc["r32"] / n,   # erreicht K.-o.-Phase
            "r16": sc["r16"] / n,
            "qf": sc["qf"] / n,
            "sf": sc["sf"] / n,
            "final": sc["final"] / n,
            "title": sc["title"] / n,
        }
    return dict(sorted(results.items(), key=lambda kv: kv[1]["title"], reverse=True))


# ----------------------------------------------------------------------------- #
# Ausgabe / CLI
# ----------------------------------------------------------------------------- #
def print_results(results: dict[str, dict[str, float]], top: int = 24) -> None:
    header = f"{'#':>3}  {'Team':<22} {'Grp':>5} {'Quali':>6} {'VF':>6} {'HF':>6} {'Fin':>6} {'Titel':>7}"
    print("\n" + header)
    print("-" * len(header))
    for rank, (team, p) in enumerate(list(results.items())[:top], 1):
        bar = "█" * int(p["title"] * 40)
        print(
            f"{rank:>3}  {team:<22} "
            f"{p['group_win']*100:>5.1f} {p['qualify']*100:>5.1f} "
            f"{p['qf']*100:>5.1f} {p['sf']*100:>5.1f} {p['final']*100:>5.1f} "
            f"{p['title']*100:>6.2f}  {bar}"
        )
    print("\nLegende: Grp=Gruppensieg  Quali=Achtelfinale  VF=Viertelfinale  "
          "HF=Halbfinale  Fin=Finale  Titel=Weltmeister (alle in %)\n")


def build_predictor(model: str):
    """Match-Predictor: 'blend' (DC+ELO-Ensemble, Default), 'dc' oder 'elo'."""
    if model == "blend":
        from src.models.blend import build_blended_predictor
        pred = build_blended_predictor(host_teams=HOST_TEAMS)
        print(f"Predictor: DC+ELO-Ensemble ({len(pred.model.teams)} Teams, "
              f"w_DC={pred.model.w_dc:.2f}, T={pred.model.temperature:.2f}, "
              f"rho={pred.model.rho:.3f})")
        return pred
    if model == "dc":
        from src.models.dixon_coles import build_dixon_coles_predictor
        pred = build_dixon_coles_predictor(host_teams=HOST_TEAMS)
        print(f"Predictor: Dixon-Coles ({len(pred.model.teams)} Teams, "
              f"home_adv={pred.model.home_adv:.2f}, rho={pred.model.rho:.3f})")
        return pred
    pred = build_elo_predictor(host_teams=HOST_TEAMS)
    print(f"Predictor: ELO-Baseline (kalibriert auf {pred.model.n_calibration_matches:,} Spielen, "
          f"mu={pred.model.mu_total:.2f}, beta={pred.model.beta:.5f}, home={pred.model.home_effect:.2f})")
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="WM 2026 Monte-Carlo-Turniersimulation")
    parser.add_argument("--simulations", type=int, default=10_000)
    parser.add_argument("--model", choices=["elo", "dc", "blend"], default="blend",
                        help="Match-Predictor: blend=DC+ELO-Ensemble (Default, stärkstes), "
                             "dc=Dixon-Coles, elo=Baseline")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--top", type=int, default=24, help="Anzahl angezeigter Teams")
    args = parser.parse_args()

    predictor = build_predictor(args.model)
    print(f"Simuliere WM 2026 — {args.simulations:,} Durchläufe ...")
    results = simulate_tournament(predictor, WM2026_GROUPS, n_simulations=args.simulations, seed=args.seed)
    print_results(results, top=args.top)


if __name__ == "__main__":
    main()
