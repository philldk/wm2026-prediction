"""
Neuronale Stufe 1 (Konzept §4): Shared Player-Encoder + DeepSets-Aggregation.

Jeder Spieler der Start-XI läuft durch denselben Encoder (Embedding + numerische
Features) → (Angriffs-, Abwehr-Beitrag). Permutationsinvariante Summe über die XI
→ Team-Angriff/-Abwehr. Stufe-2-Kopf bildet daraus Poisson-Raten:

  log λ_home = base + attack_home − defense_away + γ·heim
  log λ_away = base + attack_away − defense_home

Verlust: Poisson-NLL auf Tore + xG-Hilfsverlust (Konzept §4). Trainiert auf StatsBomb-
Klub- + Länderspiel-Daten, **zeitbasiert evaluiert** auf einem Turnier-Holdout (EM 2024)
im direkten Vergleich zu Dixon-Coles — ehrlicher Test des Mehrwerts echter Aufstellungen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src import config, metrics
from src.features.player_features import NUM_FEATURES, TrainingData, build_training_data

torch.manual_seed(config.RANDOM_SEED)
HOLDOUT_START = "2024-06-01"   # Test = Länderspiele ab diesem Datum


class DeepSetsMatch(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 8, hidden: int = 16, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=0.05)
        self.encoder = nn.Sequential(
            nn.Linear(emb_dim + NUM_FEATURES, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 2),   # [attack_contrib, defense_contrib]
        )
        self.base = nn.Parameter(torch.tensor(0.26))   # ~ log(1.3) Tore-Basis
        self.gamma = nn.Parameter(torch.tensor(0.25))  # Heimvorteil

    def _team(self, idx, num, mask):
        x = torch.cat([self.emb(idx), num], dim=-1)        # (B,P,emb+F)
        contrib = self.encoder(x) * mask.unsqueeze(-1)     # (B,P,2), Padding genullt
        agg = contrib.sum(dim=1)                           # (B,2) DeepSets-Summe
        return agg[:, 0], agg[:, 1]                        # attack, defense

    def forward(self, h_idx, h_num, h_msk, a_idx, a_num, a_msk, home_flag):
        att_h, def_h = self._team(h_idx, h_num, h_msk)
        att_a, def_a = self._team(a_idx, a_num, a_msk)
        log_lh = self.base + att_h - def_a + self.gamma * home_flag
        log_la = self.base + att_a - def_h
        return torch.exp(log_lh.clamp(-3, 3)), torch.exp(log_la.clamp(-3, 3))


def _poisson_nll(lam, k):
    return (lam - k * torch.log(lam + 1e-8)).mean()


def _to_tensors(d: TrainingData, sl: np.ndarray) -> dict:
    t = lambda a, dt=torch.float32: torch.tensor(a[sl], dtype=dt)
    return {
        "h_idx": t(d.home_idx, torch.long), "a_idx": t(d.away_idx, torch.long),
        "h_num": t(d.home_num), "a_num": t(d.away_num),
        "h_msk": t(d.home_mask), "a_msk": t(d.away_mask),
        "home_flag": t(d.home_flag),
        "hg": t(d.home_goals), "ag": t(d.away_goals),
        "hxg": t(d.home_xg), "axg": t(d.away_xg),
    }


def _outcome_probs(lam_h: np.ndarray, lam_a: np.ndarray, max_goals: int = 10) -> np.ndarray:
    from src.evaluate import _independent_outcome_probs
    return _independent_outcome_probs(lam_h, lam_a)


def train_and_evaluate(epochs: int = 400, lr: float = 5e-3, weight_decay: float = 1e-3,
                       xg_weight: float = 0.3, verbose: bool = True) -> dict:
    d = build_training_data()
    n = len(d.home_goals)
    # Zeitbasierter Split: Test = alle Länderspiele ab 2024-06-01 (Holdout).
    cutoff = np.datetime64(HOLDOUT_START)
    test_mask = (d.is_intl == 1.0) & (d.date >= cutoff)
    train_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]
    if verbose:
        print(f"  Spiele gesamt: {n:,}  |  Train: {len(train_idx):,}  |  "
              f"Test (Länderspiele ab {HOLDOUT_START}): {len(test_idx)}")
        print(f"  Spieler-Vokabular: {d.vocab.size:,}")

    tr = _to_tensors(d, train_idx)
    te = _to_tensors(d, test_idx)
    model = DeepSetsMatch(d.vocab.size)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    xg_valid = ~torch.isnan(tr["hxg"]) & ~torch.isnan(tr["axg"])
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        lam_h, lam_a = model(tr["h_idx"], tr["h_num"], tr["h_msk"],
                             tr["a_idx"], tr["a_num"], tr["a_msk"], tr["home_flag"])
        loss = _poisson_nll(lam_h, tr["hg"]) + _poisson_nll(lam_a, tr["ag"])
        if xg_valid.any():
            aux = ((lam_h[xg_valid] - tr["hxg"][xg_valid]) ** 2).mean() + \
                  ((lam_a[xg_valid] - tr["axg"][xg_valid]) ** 2).mean()
            loss = loss + xg_weight * aux
        loss.backward(); opt.step()
        if verbose and ep % 100 == 0:
            print(f"  epoch {ep:3d}  train_loss={loss.item():.4f}")

    # --- Evaluation auf dem Holdout ---
    model.eval()
    with torch.no_grad():
        lam_h, lam_a = model(te["h_idx"], te["h_num"], te["h_msk"],
                             te["a_idx"], te["a_num"], te["a_msk"], te["home_flag"])
    lam_h, lam_a = lam_h.numpy(), lam_a.numpy()
    hg = te["hg"].numpy(); ag = te["ag"].numpy()
    probs = _outcome_probs(lam_h, lam_a)
    _save(model, d.vocab)
    # Holdout-Tabelle für den fairen DC-Vergleich (gleiche Spiele).
    holdout = pd.DataFrame({
        "home_team": d.home_team[test_idx], "away_team": d.away_team[test_idx],
        "home_goals": hg, "away_goals": ag, "neutral": d.home_flag[test_idx] == 0.0,
        "p_home": probs[:, 0], "p_draw": probs[:, 1], "p_away": probs[:, 2],
        "lam_h": lam_h, "lam_a": lam_a,
    })
    return holdout


def _save(model: DeepSetsMatch, vocab) -> None:
    out = config.OUTPUT_DIR / "player_encoder.pt"
    torch.save({"state_dict": model.state_dict(), "vocab_size": vocab.size}, out)


def _metrics_row(name, probs, outcomes):
    return {"model": name, "n": len(outcomes),
            "RPS": metrics.ranked_probability_score(probs, outcomes),
            "LogLoss": metrics.log_loss(probs, outcomes),
            "Acc": metrics.accuracy(probs, outcomes)}


def compare_with_dixon_coles(holdout: pd.DataFrame) -> pd.DataFrame:
    """Neural vs. Dixon-Coles auf EXAKT denselben Holdout-Spielen (fairer Vergleich)."""
    from src.ingest.id_mapping import normalize_country
    from src.models.dixon_coles import fit_dixon_coles
    matches = pd.read_parquet(config.PROCESSED_DIR / "matches.parquet")
    dc = fit_dixon_coles(matches[matches["date"] < pd.Timestamp(HOLDOUT_START)],
                         ref_date=pd.Timestamp(HOLDOUT_START), min_matches=8)
    known = set(dc.teams)

    h = holdout.copy()
    h["h_dc"] = h["home_team"].map(normalize_country)
    h["a_dc"] = h["away_team"].map(normalize_country)
    h = h[h["h_dc"].isin(known) & h["a_dc"].isin(known)].reset_index(drop=True)
    if h.empty:
        return pd.DataFrame()

    dc_rows = []
    for r in h.itertuples(index=False):
        p = dc.outcome_probs(r.h_dc, r.a_dc, neutral=bool(r.neutral))
        dc_rows.append([p["home"], p["draw"], p["away"]])
    dc_probs = np.array(dc_rows)
    nn_probs = h[["p_home", "p_draw", "p_away"]].to_numpy()
    outcomes = metrics.outcomes_from_goals(h["home_goals"].to_numpy(), h["away_goals"].to_numpy())

    res = pd.DataFrame([
        _metrics_row("Neural (DeepSets)", nn_probs, outcomes),
        _metrics_row("Dixon-Coles", dc_probs, outcomes),
    ]).set_index("model")
    return res


def main() -> None:
    print("=== Neuronale Stufe 1: DeepSets-Player-Encoder ===")
    holdout = train_and_evaluate()
    res = compare_with_dixon_coles(holdout)
    print(f"\n  Neural vs. Dixon-Coles auf identischem Holdout ({len(holdout)} Spiele, "
          f"davon DC-bekannt im Vergleich):")
    print(res.round(4).to_string())
    if not res.empty:
        diff = res.loc["Neural (DeepSets)", "RPS"] - res.loc["Dixon-Coles", "RPS"]
        verdict = "Neural besser" if diff < 0 else "Dixon-Coles besser/gleich"
        print(f"\n  ΔRPS (Neural − DC) = {diff:+.4f}  → {verdict}")


if __name__ == "__main__":
    main()
