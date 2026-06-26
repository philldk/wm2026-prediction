"""
Produktionsmodell: **DC+ELO-Ensemble** (Konzept §4 "Ensemble").

Auf dem Validierungsfenster getunt und auf dem Holdout bestätigt (src/ensemble.py):
  p = T( w·p_DC + (1−w)·p_ELO )   mit w=0.50, T=1.05
  → Test-RPS 0.1632 (2024–26) vs. 0.1645 (DC allein) / 0.1679 (ELO allein).

Die Mischung passiert auf **Score-Matrix-Ebene** (Mixtur zweier Tor-Verteilungen:
Dixon-Coles-Matrix + unabhängige ELO-Poisson-Matrix). Die Temperatur-Kalibrierung
wird exakt auf die 1X2-Aggregate angewendet und per Regionen-Tilting in die Matrix
zurückgespielt — dadurch liefert dieselbe Matrix konsistent:
  - kalibrierte 1X2-Wahrscheinlichkeiten,
  - wahrscheinlichstes Ergebnis (Matrix-Modus),
  - erwartete Tore (Matrix-Erwartungswert),
  - Sampling für die Monte-Carlo-Simulation (``sample_goals``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config
from src.match_predictor import EloGoalModel, calibrate_elo_goal_model, _clamp
from src.models.dixon_coles import DixonColesModel, fit_dixon_coles

MAX_GOALS = 10
_DEFAULT_ELO = 1500.0


def _poisson_vector(lam: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    gx = np.arange(max_goals + 1)
    fac = np.array([math.factorial(k) for k in gx], dtype=float)
    return np.exp(-lam) * lam**gx / fac


def tilt_matrix_to_probs(mat: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Skaliert die drei Ausgangs-Regionen (Heimsieg/Remis/Auswärtssieg) der Matrix so,
    dass ihre Aggregate exakt ``target`` treffen; die bedingte Ergebnisverteilung
    innerhalb jeder Region bleibt unverändert.
    """
    p_home = np.tril(mat, -1).sum()
    p_draw = np.trace(mat)
    p_away = np.triu(mat, 1).sum()
    out = mat.copy()
    n = mat.shape[0]
    il = np.tril_indices(n, -1)
    iu = np.triu_indices(n, 1)
    if p_home > 0:
        out[il] *= target[0] / p_home
    if p_draw > 0:
        out[np.diag_indices(n)] *= target[1] / p_draw
    if p_away > 0:
        out[iu] *= target[2] / p_away
    return out / out.sum()


def _temperature(p: np.ndarray, T: float) -> np.ndarray:
    q = np.clip(p, 1e-12, 1.0) ** (1.0 / T)
    return q / q.sum()


@dataclass
class BlendedModel:
    """DC+ELO-Mixtur mit Temperatur-Kalibrierung — gleiche API wie ``DixonColesModel``."""

    dc: DixonColesModel
    elo_ratings: dict[str, float]
    goal_model: EloGoalModel
    w_dc: float = config.DC_BLEND_WEIGHT
    temperature: float = config.BLEND_TEMPERATURE

    @property
    def teams(self) -> list[str]:
        return self.dc.teams

    @property
    def home_adv(self) -> float:
        return self.dc.home_adv

    @property
    def rho(self) -> float:
        return self.dc.rho

    def _elo_rates(self, home: str, away: str, neutral: bool) -> tuple[float, float]:
        diff = (self.elo_ratings.get(home, _DEFAULT_ELO)
                - self.elo_ratings.get(away, _DEFAULT_ELO))
        gm = self.goal_model
        delta = gm.beta * diff + gm.home_effect * (0.0 if neutral else 1.0)
        return (_clamp((gm.mu_total + delta) / 2.0), _clamp((gm.mu_total - delta) / 2.0))

    def score_matrix(self, home: str, away: str, neutral: bool = True,
                     max_goals: int = MAX_GOALS) -> np.ndarray:
        """Kalibrierte Misch-Matrix: w·M_DC + (1−w)·M_ELO, dann Temperatur via Tilting."""
        m_dc = self.dc.score_matrix(home, away, neutral, max_goals=max_goals)
        lam_e, mu_e = self._elo_rates(home, away, neutral)
        m_elo = np.outer(_poisson_vector(lam_e, max_goals), _poisson_vector(mu_e, max_goals))
        m_elo /= m_elo.sum()
        mix = self.w_dc * m_dc + (1.0 - self.w_dc) * m_elo
        raw = np.array([np.tril(mix, -1).sum(), np.trace(mix), np.triu(mix, 1).sum()])
        return tilt_matrix_to_probs(mix, _temperature(raw, self.temperature))

    def rates(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        """Erwartete Tore = Erwartungswert der kalibrierten Misch-Matrix."""
        mat = self.score_matrix(home, away, neutral)
        gx = np.arange(mat.shape[0], dtype=float)
        return _clamp(float(gx @ mat.sum(axis=1))), _clamp(float(gx @ mat.sum(axis=0)))

    def outcome_probs(self, home: str, away: str, neutral: bool = True) -> dict[str, float]:
        mat = self.score_matrix(home, away, neutral)
        return {"home": float(np.tril(mat, -1).sum()),
                "draw": float(np.trace(mat)),
                "away": float(np.triu(mat, 1).sum())}


@dataclass
class BlendedPredictor:
    """``MatchPredictor``-Adapter mit Matrix-Sampling für die Turnier-Simulation."""

    model: BlendedModel | MarketAnchoredModel
    host_teams: frozenset[str] = frozenset()
    _cache: dict[tuple[str, str, bool], tuple[np.ndarray, int]] = field(
        default_factory=dict, repr=False)

    def _use_neutral(self, home: str, neutral: bool) -> bool:
        # Heimvorteil nur, wenn das nominelle Heimteam Gastgeber ist und nicht neutral.
        return neutral or home not in self.host_teams

    def __call__(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        return self.model.rates(home, away, neutral=self._use_neutral(home, neutral))

    def sample_goals(self, home: str, away: str, rng: np.random.Generator,
                     neutral: bool = True) -> tuple[int, int]:
        """Sampelt ein Ergebnis direkt aus der kalibrierten Misch-Matrix (gecacht)."""
        key = (home, away, self._use_neutral(home, neutral))
        if key not in self._cache:
            mat = self.model.score_matrix(home, away, neutral=key[2])
            self._cache[key] = (np.cumsum(mat.ravel()), mat.shape[0])
        cum, n = self._cache[key]
        idx = int(np.searchsorted(cum, rng.random(), side="right"))
        idx = min(idx, n * n - 1)
        return idx // n, idx % n


@dataclass
class MarketAnchoredModel:
    """
    Markt-Anker um ein Basis-Modell (Konzept §6: Buchmacher ≈ praktische Obergrenze).

    Für Spiele mit gescrapten Quoten (src/ingest/wc_odds.py) wird die Modell-Matrix
    per IPF-Tilting an die geblendeten Markt-Targets angepasst:
      - 1X2:  p = (1−w)·p_Modell + w·p_Markt   (Regionen-Tilt)
      - Tore: P(Summe > Linie) analog geblendet (Schwellen-Tilt)
    Spiele ohne Quoten (z. B. hypothetische K.-o.-Paarungen) → unverändertes Basis-Modell.
    """

    base: BlendedModel
    market: dict[tuple[str, str], dict]
    w_market: float = config.MARKET_BLEND_WEIGHT
    n_iter: int = 25

    @property
    def teams(self) -> list[str]:
        return self.base.teams

    @property
    def rho(self) -> float:
        return self.base.rho

    @property
    def w_dc(self) -> float:
        return self.base.w_dc

    @property
    def temperature(self) -> float:
        return self.base.temperature

    def _lookup(self, home: str, away: str) -> dict | None:
        entry = self.market.get((home, away))
        if entry is not None:
            return entry
        rev = self.market.get((away, home))
        if rev is not None:  # gespeicherte Orientierung umdrehen
            return {"probs": rev["probs"][::-1].copy(),
                    "total_line": rev["total_line"], "p_over": rev["p_over"]}
        return None

    def score_matrix(self, home: str, away: str, neutral: bool = True,
                     max_goals: int = MAX_GOALS) -> np.ndarray:
        mat = self.base.score_matrix(home, away, neutral, max_goals=max_goals)
        entry = self._lookup(home, away)
        if entry is None:
            return mat
        w = self.w_market
        raw = np.array([np.tril(mat, -1).sum(), np.trace(mat), np.triu(mat, 1).sum()])
        target_1x2 = (1.0 - w) * raw + w * entry["probs"]

        line, p_over_mkt = entry["total_line"], entry["p_over"]
        target_over = None
        if line is not None and p_over_mkt is not None:
            gx = np.arange(max_goals + 1)
            over_mask = (gx[:, None] + gx[None, :]) > line
            target_over = (1.0 - w) * float(mat[over_mask].sum()) + w * p_over_mkt

        for _ in range(self.n_iter):
            mat = tilt_matrix_to_probs(mat, target_1x2)
            if target_over is None:
                break
            cur = float(mat[over_mask].sum())
            if 0.0 < cur < 1.0:
                mat[over_mask] *= target_over / cur
                mat[~over_mask] *= (1.0 - target_over) / (1.0 - cur)
                mat /= mat.sum()
        return tilt_matrix_to_probs(mat, target_1x2)  # 1X2 exakt treffen

    def rates(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        mat = self.score_matrix(home, away, neutral)
        gx = np.arange(mat.shape[0], dtype=float)
        return _clamp(float(gx @ mat.sum(axis=1))), _clamp(float(gx @ mat.sum(axis=0)))

    def outcome_probs(self, home: str, away: str, neutral: bool = True) -> dict[str, float]:
        mat = self.score_matrix(home, away, neutral)
        return {"home": float(np.tril(mat, -1).sum()),
                "draw": float(np.trace(mat)),
                "away": float(np.triu(mat, 1).sum())}


def build_blended_model(matches: pd.DataFrame | None = None) -> BlendedModel:
    """Fittet das Produktions-Ensemble auf dem vollen Datenstand (getunte Defaults)."""
    if matches is None:
        matches = pd.read_parquet(config.PROCESSED_DIR / "matches.parquet")
    dc = fit_dixon_coles(matches, min_matches=8)
    elo_df = pd.read_parquet(config.PROCESSED_DIR / "elo_current.parquet")
    elo_ratings = dict(zip(elo_df["team"], elo_df["elo"].astype(float)))
    elo_hist = pd.read_parquet(config.PROCESSED_DIR / "elo_history.parquet")
    gm = calibrate_elo_goal_model(elo_hist, matches)
    return BlendedModel(dc=dc, elo_ratings=elo_ratings, goal_model=gm)


def build_blended_predictor(host_teams: frozenset[str] = frozenset(),
                            matches: pd.DataFrame | None = None,
                            market: bool = True) -> BlendedPredictor:
    """Produktions-Predictor: Ensemble, optional markt-geankert (falls Quoten vorhanden)."""
    model = build_blended_model(matches)
    if market:
        from src.ingest.wc_odds import load_market
        mkt = load_market()
        if mkt:
            print(f"  Markt-Anker aktiv: {len(mkt)} Spiele mit Quoten "
                  f"(w_Markt={config.MARKET_BLEND_WEIGHT:.2f})")
            model = MarketAnchoredModel(base=model, market=mkt)
    return BlendedPredictor(model=model, host_teams=host_teams)
