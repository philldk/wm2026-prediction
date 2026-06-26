"""
Schritt E / Konzept §4 Stufe 2: zeit-gewichtetes **Dixon-Coles**-Modell.

Klassischer Tor-Kopf für Fußballprognosen (Dixon & Coles 1997) — laut Literatur
weiterhin die State-of-the-Art-Baseline. Lernt je Team eine Angriffs- und eine
Abwehr-Stärke direkt aus den Ergebnissen (keine Aufstellungen nötig) und korrigiert
mit ρ die bekannte Unterschätzung niedriger Ergebnisse (0:0, 1:0, 0:1, 1:1).

  λ_home = exp(attack[home] − defense[away] + γ·heim)
  λ_away = exp(attack[away] − defense[home])
  P(x,y) = τ(x,y; λ,μ,ρ) · Poisson(x; λ) · Poisson(y; μ)

**Zeit-Gewichtung** (Dixon-Coles 1997, dashee87): jüngere Spiele zählen mehr,
Gewicht w_i = exp(−ξ·Δt) mit Halbwertszeit aus der Config. Heimvorteil γ greift
nur bei nicht-neutralen Spielen.

Fit per MLE (scipy L-BFGS-B) mit analytischem Gradienten. Wird als ``MatchPredictor``
(``DixonColesPredictor``) für die Turnier-Simulation (Schritt H) exponiert.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src import config
from src.match_predictor import _clamp  # gemeinsamer Lambda-Clamp

_RHO_BOUNDS = (-0.18, 0.18)   # hält τ für niedrige Ergebnisse positiv
_TAU_FLOOR = 1e-8

# Match-Importance (Ley/Van de Wiele/Van Eetvelde 2019): Freundschaftsspiele tragen
# weniger Information über die Turnierstärke → geringeres Gewicht im Fit.
# Endrunden (höchster Einsatz) können optional über `tier1_boost` aufgewertet werden.
_FRIENDLY_TOURNAMENTS = frozenset({"Friendly", "FIFA Series"})
_TIER1_TOURNAMENTS = frozenset({
    "FIFA World Cup", "UEFA Euro", "Copa América", "African Cup of Nations",
    "AFC Asian Cup", "Gold Cup", "Confederations Cup", "Oceania Nations Cup",
})


def importance_weights(matches: pd.DataFrame, friendly_weight: float,
                       tier1_boost: float) -> np.ndarray:
    """Gewicht je Spiel nach Wettbewerbs-Bedeutung; 1.0 falls `tournament` fehlt."""
    if "tournament" not in matches.columns:
        return np.ones(len(matches))
    t = matches["tournament"]
    w = np.ones(len(matches))
    w[t.isin(_FRIENDLY_TOURNAMENTS).to_numpy()] = friendly_weight
    w[t.isin(_TIER1_TOURNAMENTS).to_numpy()] = tier1_boost
    return w


# --------------------------------------------------------------------------- #
# Dixon-Coles τ-Korrektur (niedrige Ergebnisse)
# --------------------------------------------------------------------------- #
def tau(x: np.ndarray, y: np.ndarray, lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
    """Korrekturfaktor für die Zellen (0,0),(0,1),(1,0),(1,1); sonst 1."""
    t = np.ones_like(lam, dtype=float)
    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)
    t[m00] = 1.0 - lam[m00] * mu[m00] * rho
    t[m01] = 1.0 + lam[m01] * rho
    t[m10] = 1.0 + mu[m10] * rho
    t[m11] = 1.0 - rho
    return t


def _tau_grad(x, y, lam, mu, rho):
    """∂τ/∂λ, ∂τ/∂μ, ∂τ/∂ρ je Spiel (für den analytischen Gradienten)."""
    dl = np.zeros_like(lam); dm = np.zeros_like(lam); dr = np.zeros_like(lam)
    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)
    dl[m00] = -mu[m00] * rho; dm[m00] = -lam[m00] * rho; dr[m00] = -lam[m00] * mu[m00]
    dl[m01] = rho;            dr[m01] = lam[m01]
    dm[m10] = rho;            dr[m10] = mu[m10]
    dr[m11] = -1.0
    return dl, dm, dr


# --------------------------------------------------------------------------- #
# Trainingsdaten vorbereiten
# --------------------------------------------------------------------------- #
@dataclass
class _FitData:
    teams: list[str]
    team_idx: dict[str, int]
    h: np.ndarray
    a: np.ndarray
    x: np.ndarray
    y: np.ndarray
    home_flag: np.ndarray
    w: np.ndarray


def _prepare(matches: pd.DataFrame, half_life_days: float, ref_date: pd.Timestamp,
             friendly_weight: float = 1.0, tier1_boost: float = 1.0) -> _FitData:
    df = matches.dropna(subset=["home_score", "away_score"]).copy()
    teams = sorted(set(df["home_team"]) | set(df["away_team"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    h = df["home_team"].map(team_idx).to_numpy()
    a = df["away_team"].map(team_idx).to_numpy()
    x = df["home_score"].to_numpy(dtype=int)
    y = df["away_score"].to_numpy(dtype=int)
    home_flag = (~df["neutral"].astype(bool)).to_numpy(dtype=float)
    xi = math.log(2.0) / half_life_days
    age_days = (ref_date - df["date"]).dt.days.to_numpy(dtype=float)
    w = np.exp(-xi * np.clip(age_days, 0, None))
    w = w * importance_weights(df, friendly_weight, tier1_boost)
    return _FitData(teams, team_idx, h, a, x, y, home_flag, w)


# --------------------------------------------------------------------------- #
# Modell
# --------------------------------------------------------------------------- #
@dataclass
class DixonColesModel:
    teams: list[str]
    attack: dict[str, float]
    defense: dict[str, float]
    home_adv: float
    rho: float
    mean_attack: float = 0.0
    mean_defense: float = 0.0

    # ---- Vorhersage ----
    def rates(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        a_h = self.attack.get(home, self.mean_attack)
        d_h = self.defense.get(home, self.mean_defense)
        a_a = self.attack.get(away, self.mean_attack)
        d_a = self.defense.get(away, self.mean_defense)
        gamma = 0.0 if neutral else self.home_adv
        lam = _clamp(math.exp(a_h - d_a + gamma))
        mu = _clamp(math.exp(a_a - d_h))
        return lam, mu

    def score_matrix(self, home: str, away: str, neutral: bool = True, max_goals: int = 10) -> np.ndarray:
        lam, mu = self.rates(home, away, neutral)
        gx = np.arange(max_goals + 1)
        ph = np.exp(-lam) * lam**gx / np.array([math.factorial(k) for k in gx])
        pa = np.exp(-mu) * mu**gx / np.array([math.factorial(k) for k in gx])
        mat = np.outer(ph, pa)
        # τ-Korrektur auf die vier niedrigen Zellen.
        mat[0, 0] *= 1.0 - lam * mu * self.rho
        mat[0, 1] *= 1.0 + lam * self.rho
        mat[1, 0] *= 1.0 + mu * self.rho
        mat[1, 1] *= 1.0 - self.rho
        return mat / mat.sum()

    def outcome_probs(self, home: str, away: str, neutral: bool = True) -> dict[str, float]:
        mat = self.score_matrix(home, away, neutral)
        p_home = float(np.tril(mat, -1).sum())
        p_draw = float(np.trace(mat))
        p_away = float(np.triu(mat, 1).sum())
        return {"home": p_home, "draw": p_draw, "away": p_away}


# --------------------------------------------------------------------------- #
# MLE-Fit
# --------------------------------------------------------------------------- #
def _unpack(params: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    return params[:n], params[n:2 * n], params[2 * n], params[2 * n + 1]


def _nll_and_grad(params: np.ndarray, d: _FitData) -> tuple[float, np.ndarray]:
    n = len(d.teams)
    attack, defense, gamma, rho = _unpack(params, n)
    eta_h = attack[d.h] - defense[d.a] + gamma * d.home_flag
    eta_a = attack[d.a] - defense[d.h]
    lam = np.exp(np.clip(eta_h, -10, 10))
    mu = np.exp(np.clip(eta_a, -10, 10))

    t = np.maximum(tau(d.x, d.y, lam, mu, rho), _TAU_FLOOR)
    # log-Likelihood (ohne Fakultäts-Konstanten), zeit-gewichtet
    ll = np.log(t) + d.x * np.log(lam) - lam + d.y * np.log(mu) - mu
    nll = -float(np.sum(d.w * ll))

    # Gradient
    dtl, dtm, dtr = _tau_grad(d.x, d.y, lam, mu, rho)
    dll_deta_h = (dtl / t) * lam + d.x - lam          # ∂ll/∂η_h
    dll_deta_a = (dtm / t) * mu + d.y - mu            # ∂ll/∂η_a
    g_attack = np.zeros(n); g_defense = np.zeros(n)
    np.add.at(g_attack, d.h, d.w * dll_deta_h)
    np.add.at(g_attack, d.a, d.w * dll_deta_a)
    np.add.at(g_defense, d.a, -d.w * dll_deta_h)
    np.add.at(g_defense, d.h, -d.w * dll_deta_a)
    g_gamma = float(np.sum(d.w * dll_deta_h * d.home_flag))
    g_rho = float(np.sum(d.w * (dtr / t)))

    grad = np.concatenate([g_attack, g_defense, [g_gamma, g_rho]])
    return nll, -grad  # NLL → negatives Vorzeichen


def fit_dixon_coles(
    matches: pd.DataFrame,
    half_life_days: float = config.DC_HALFLIFE_DAYS,
    ref_date: pd.Timestamp | None = None,
    min_matches: int = 5,
    maxiter: int = 200,
    friendly_weight: float = config.DC_FRIENDLY_WEIGHT,
    tier1_boost: float = config.DC_TIER1_BOOST,
) -> DixonColesModel:
    """Fittet das zeit-gewichtete Dixon-Coles-Modell per MLE."""
    df = matches.dropna(subset=["home_score", "away_score"]).copy()
    # Teams mit zu wenig Spielen herausfiltern (instabile Schätzung).
    counts = pd.concat([df["home_team"], df["away_team"]]).value_counts()
    keep = set(counts[counts >= min_matches].index)
    df = df[df["home_team"].isin(keep) & df["away_team"].isin(keep)]
    if ref_date is None:
        ref_date = df["date"].max()

    d = _prepare(df, half_life_days, ref_date, friendly_weight, tier1_boost)
    n = len(d.teams)
    x0 = np.concatenate([np.zeros(n), np.zeros(n), [0.25, -0.05]])
    bounds = [(-3, 3)] * (2 * n) + [(-1.0, 1.0), _RHO_BOUNDS]

    res = minimize(_nll_and_grad, x0, args=(d,), jac=True, method="L-BFGS-B",
                   bounds=bounds, options={"maxiter": maxiter})
    attack, defense, gamma, rho = _unpack(res.x, n)
    return DixonColesModel(
        teams=d.teams,
        attack=dict(zip(d.teams, attack)),
        defense=dict(zip(d.teams, defense)),
        home_adv=float(gamma),
        rho=float(rho),
        mean_attack=float(attack.mean()),
        mean_defense=float(defense.mean()),
    )


# --------------------------------------------------------------------------- #
# MatchPredictor-Adapter (für die Turnier-Simulation)
# --------------------------------------------------------------------------- #
@dataclass
class DixonColesPredictor:
    """Hängt das Dixon-Coles-Modell als ``MatchPredictor`` in die Simulation ein."""

    model: DixonColesModel
    host_teams: frozenset[str] = frozenset()

    def __call__(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        # Heimvorteil nur, wenn das nominelle Heimteam Gastgeber ist und nicht neutral.
        use_neutral = neutral or home not in self.host_teams
        return self.model.rates(home, away, neutral=use_neutral)


def build_dixon_coles_predictor(
    matches: pd.DataFrame | None = None,
    host_teams: frozenset[str] = frozenset(),
    since_year: int = 2014,
    **fit_kwargs,
) -> DixonColesPredictor:
    """Fittet ein aktuelles Dixon-Coles-Modell (Zeitfenster ab ``since_year``) als Predictor."""
    if matches is None:
        matches = pd.read_parquet(config.PROCESSED_DIR / "matches.parquet")
    if since_year is not None:
        matches = matches[matches["date"].dt.year >= since_year]
    model = fit_dixon_coles(matches, **fit_kwargs)
    return DixonColesPredictor(model=model, host_teams=host_teams)
