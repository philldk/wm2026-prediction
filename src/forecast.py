"""
WM-2026-Gruppenphase: Tor-Einschätzung je Spiel (Dixon-Coles).

Für jedes der 12 Gruppen × 6 = 72 Gruppenspiele:
  - erwartete Tore beider Teams (Poisson-Raten λ)
  - wahrscheinlichstes exaktes Ergebnis (Modus der Dixon-Coles-Ergebnis-Matrix, ρ-korrigiert)
  - 1X2-Wahrscheinlichkeiten (Sieg / Unentschieden / Sieg)
  - daraus je Gruppe eine erwartete Tabelle (erwartete Punkte/Tore)

Heimvorteil greift nur für die Gastgeber (USA/Kanada/Mexiko) in ihren Spielen; sonst neutral.
Rechnet mit dem **DC+ELO-Ensemble** (Produktionsmodell, src/models/blend.py); `model="dc"`
für reines Dixon-Coles.

CLI:  python -m src.forecast   ·   python main.py groups
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.models.dixon_coles import DixonColesModel, build_dixon_coles_predictor
from src.simulate import HOST_TEAMS
from wm2026_groups import WM2026_GROUPS

MAX_GOALS = 8


@dataclass(frozen=True)
class MatchForecast:
    home: str
    away: str
    lam_home: float
    lam_away: float
    score_home: int
    score_away: int
    score_prob: float
    p_home: float
    p_draw: float
    p_away: float


def _oriented_matrix(model, t1: str, t2: str) -> np.ndarray:
    """Ergebnis-Matrix für (t1, t2) inkl. Gastgeber-Heimvorteil (duck-typed: DC/Ensemble)."""
    if t1 in HOST_TEAMS and t2 not in HOST_TEAMS:
        return model.score_matrix(t1, t2, neutral=False)        # t1 daheim
    if t2 in HOST_TEAMS and t1 not in HOST_TEAMS:
        return model.score_matrix(t2, t1, neutral=False).T      # t2 daheim → transponieren
    return model.score_matrix(t1, t2, neutral=True)             # neutraler Ort


def _score_matrix(lam1: float, lam2: float, rho: float) -> np.ndarray:
    """Dixon-Coles-Ergebnismatrix P(i,j) aus expliziten Raten (ρ-Korrektur niedriger Ergebnisse)."""
    gx = np.arange(MAX_GOALS + 1)
    fac = np.array([math.factorial(k) for k in gx], dtype=float)
    p1 = np.exp(-lam1) * lam1**gx / fac
    p2 = np.exp(-lam2) * lam2**gx / fac
    mat = np.outer(p1, p2)
    mat[0, 0] *= 1.0 - lam1 * lam2 * rho
    mat[0, 1] *= 1.0 + lam1 * rho
    mat[1, 0] *= 1.0 + lam2 * rho
    mat[1, 1] *= 1.0 - rho
    return mat / mat.sum()


def forecast_match(model, t1: str, t2: str) -> MatchForecast:
    mat = _oriented_matrix(model, t1, t2)
    gx = np.arange(mat.shape[0], dtype=float)
    lam1 = float(gx @ mat.sum(axis=1))      # erwartete Tore = Matrix-Erwartungswert
    lam2 = float(gx @ mat.sum(axis=0))
    i, j = np.unravel_index(int(mat.argmax()), mat.shape)
    return MatchForecast(
        home=t1, away=t2, lam_home=lam1, lam_away=lam2,
        score_home=int(i), score_away=int(j), score_prob=float(mat[i, j]),
        p_home=float(np.tril(mat, -1).sum()), p_draw=float(np.trace(mat)),
        p_away=float(np.triu(mat, 1).sum()),
    )


def forecast_group(model, teams: list[str]) -> list[MatchForecast]:
    return [forecast_match(model, teams[i], teams[j])
            for i in range(len(teams)) for j in range(i + 1, len(teams))]


def _expected_table(teams: list[str], matches: list[MatchForecast]) -> list[tuple]:
    """Erwartete Tabelle: erwartete Punkte + erwartete Tordifferenz je Team."""
    pts = {t: 0.0 for t in teams}
    gf = {t: 0.0 for t in teams}
    ga = {t: 0.0 for t in teams}
    for m in matches:
        pts[m.home] += 3 * m.p_home + 1 * m.p_draw
        pts[m.away] += 3 * m.p_away + 1 * m.p_draw
        gf[m.home] += m.lam_home; ga[m.home] += m.lam_away
        gf[m.away] += m.lam_away; ga[m.away] += m.lam_home
    rows = [(t, pts[t], gf[t] - ga[t], gf[t]) for t in teams]
    return sorted(rows, key=lambda r: (r[1], r[2], r[3]), reverse=True)


def print_group_forecasts(model, groups: dict[str, list[str]]) -> None:
    for gname, teams in groups.items():
        matches = forecast_group(model, teams)
        print(f"\n=== Gruppe {gname} ===")
        for m in matches:
            bar = f"Sieg {m.p_home*100:>4.0f}% · X {m.p_draw*100:>4.0f}% · Sieg {m.p_away*100:>4.0f}%"
            print(f"  {m.home:<16} {m.score_home}–{m.score_away} {m.away:<16}"
                  f"  (xG {m.lam_home:.1f}–{m.lam_away:.1f} · {bar})")
        print(f"  {'— erwartete Tabelle —':<40} Pkt   TD    Tore")
        for rank, (t, p, gd, g) in enumerate(_expected_table(teams, matches), 1):
            print(f"  {rank}. {t:<37} {p:>4.1f}  {gd:>+4.1f}  {g:>4.1f}")


def _group_tables(model, groups: dict[str, list[str]]) -> dict:
    """Erwartete Tabellen je Gruppe als `Standing`-Objekte (für die K.-o.-Setzung)."""
    from src.simulate import Standing
    tables = {}
    for g, teams in groups.items():
        pts = {t: 0.0 for t in teams}; gf = {t: 0.0 for t in teams}; ga = {t: 0.0 for t in teams}
        for m in forecast_group(model, teams):
            pts[m.home] += 3 * m.p_home + m.p_draw; pts[m.away] += 3 * m.p_away + m.p_draw
            gf[m.home] += m.lam_home; ga[m.home] += m.lam_away
            gf[m.away] += m.lam_away; ga[m.away] += m.lam_home
        standings = [Standing(t, g, pts[t], gf[t], ga[t]) for t in teams]
        tables[g] = sorted(standings, key=lambda s: s.primary_key, reverse=True)
    return tables


def _ko_result(model, a: str, b: str) -> tuple[str, str]:
    """Vorhergesagtes K.-o.-Ergebnis → (Gewinner, Ergebnis-Text). Remis ⇒ Elfmeterschießen."""
    f = forecast_match(model, a, b)
    i, j = f.score_home, f.score_away
    if i > j:
        return a, f"{i}–{j}"
    if j > i:
        return b, f"{i}–{j}"
    winner = a if f.p_home >= f.p_away else b   # Modus = Remis → V/Elfmeter
    return winner, f"{i}–{j} i.E. ({winner})"


def print_knockout_forecast(model, groups: dict[str, list[str]]) -> None:
    import numpy as np
    from src.simulate import build_bracket, select_qualifiers

    tables = _group_tables(model, groups)
    winners, runners, thirds = select_qualifiers(tables, np.random.default_rng(0))
    bracket = build_bracket(winners, runners, thirds)

    print("\n" + "=" * 60)
    print("K.-O.-RUNDE — vorhergesagtes Ergebnis je Spiel")
    print("(Setzung nach erwarteter Gruppenphasen-Leistung; Modell-Bracket.)")
    qual = ", ".join(sorted(s.team for s in thirds))
    print(f"Beste 8 Gruppendritte: {qual}")

    current = [s.team for s in bracket]
    for stage in ["Sechzehntelfinale (Round of 32)", "Achtelfinale", "Viertelfinale",
                  "Halbfinale", "Finale"]:
        print(f"\n--- {stage} ---")
        winners_round = []
        for k in range(0, len(current), 2):
            a, b = current[k], current[k + 1]
            w, score = _ko_result(model, a, b)
            print(f"  {a:<22} {score:<14} {b:<22} →  {w}")
            winners_round.append(w)
        current = winners_round
    print(f"\n🏆  Vorhergesagter Weltmeister: {current[0]}\n")


def _build_model(model: str = "blend"):
    """Produktionsmodell für die Prognose: 'blend' (Default) oder 'dc'."""
    if model == "blend":
        from src.models.blend import build_blended_predictor
        mdl = build_blended_predictor(host_teams=HOST_TEAMS).model
        print(f"Modell: DC+ELO-Ensemble ({len(mdl.teams)} Teams, w_DC={mdl.w_dc:.2f}, "
              f"T={mdl.temperature:.2f}, rho={mdl.rho:.3f})")
        return mdl
    pred = build_dixon_coles_predictor(host_teams=HOST_TEAMS)
    print(f"Modell: Dixon-Coles ({len(pred.model.teams)} Teams, home_adv={pred.model.home_adv:.2f}, "
          f"rho={pred.model.rho:.3f})")
    return pred.model


def run(knockout: bool = True, model: str = "blend") -> None:
    print("WM 2026 — Spielprognose")
    print("Gruppen: offizieller Draw (Quelle ESPN). Gastgeber USA/Mexico/Canada mit Heimvorteil.")
    mdl = _build_model(model)
    print_group_forecasts(mdl, WM2026_GROUPS)
    if knockout:
        print_knockout_forecast(mdl, WM2026_GROUPS)


if __name__ == "__main__":
    run()
