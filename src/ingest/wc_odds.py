"""
WM-2026-Marktquoten — DraftKings-Moneylines via offenes ESPN-JSON-API.

Der Buchmacher-Benchmark (src/calibrate_odds.py) zeigt: der Markt ist ~7 % besser
(RPS) als unser Modell. Für die tatsächliche WM-Prognose ankern wir das Modell daher
an den aktuellen Quoten der 72 Gruppenspiele (Konzept §6: Markt = praktische Obergrenze).

  scoreboard?dates=20260611-20260627 → 72 Events mit odds[0].moneyline {home,draw,away}

Amerikanische Quoten → Dezimalquoten → implizite Wahrscheinlichkeiten, Overround
proportional entfernt. Team-Namen auf martj42-Schreibweise normalisiert (wie Draw).

CLI:  python -m src.ingest.wc_odds
Ausgabe:  data/processed/wc2026_odds.parquet
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd

from src import config

SCOREBOARD_URL = ("https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/"
                  "scoreboard?dates={dates}&limit=300")
GROUP_STAGE_DATES = "20260611-20260627"
OUT_PATH = config.PROCESSED_DIR / "wc2026_odds.parquet"

# ESPN-Anzeigenamen → martj42-Schreibweise (Rest stimmt bereits überein).
ESPN_TO_MARTJ42 = {
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Congo DR": "DR Congo",
    "Czechia": "Czech Republic",
    "Türkiye": "Turkey",
}


def american_to_decimal(ml: float) -> float:
    """Amerikanische Moneyline → Dezimalquote (+150 → 2.5, −200 → 1.5)."""
    ml = float(ml)
    if ml > 0:
        return 1.0 + ml / 100.0
    return 1.0 + 100.0 / abs(ml)


def _norm_team(name: str) -> str:
    return ESPN_TO_MARTJ42.get(name, name)


def _pick_ml(side: dict) -> float | None:
    """Moneyline einer Seite: bevorzugt Schlussquote (close), sonst open/current."""
    for key in ("close", "current", "open"):
        odds = side.get(key, {}).get("odds")
        if odds not in (None, "", "EVEN"):
            return float(str(odds).replace("+", ""))
        if odds == "EVEN":
            return 100.0
    return None


def parse_scoreboard(payload: dict) -> pd.DataFrame:
    """ESPN-Scoreboard-JSON → eine Zeile je Spiel mit de-vigged 1X2-Wahrscheinlichkeiten."""
    rows = []
    for event in payload.get("events", []):
        comp = event["competitions"][0]
        teams = {c["homeAway"]: _norm_team(c["team"]["displayName"])
                 for c in comp["competitors"]}
        odds_list = comp.get("odds") or []
        if not odds_list:
            continue
        odds_entry = next((o for o in odds_list if isinstance(o, dict)), None)
        if odds_entry is None:
            continue
        ml = odds_entry.get("moneyline") or {}
        ml_h = _pick_ml(ml.get("home", {}))
        ml_a = _pick_ml(ml.get("away", {}))
        ml_d = _pick_ml(ml.get("draw", {}))
        if ml_d is None and odds_entry.get("drawOdds", {}).get("moneyLine") is not None:
            ml_d = float(odds_entry["drawOdds"]["moneyLine"])
        if None in (ml_h, ml_a, ml_d):
            continue
        inv = np.array([1.0 / american_to_decimal(ml_h),
                        1.0 / american_to_decimal(ml_d),
                        1.0 / american_to_decimal(ml_a)])
        probs = inv / inv.sum()   # Overround proportional entfernen

        # Tor-Summen-Markt (Over/Under): Linie + de-vigged P(über Linie).
        total = odds_entry.get("total") or {}
        ml_over = _pick_ml(total.get("over", {}))
        ml_under = _pick_ml(total.get("under", {}))
        total_line = odds_entry.get("overUnder")
        p_over = np.nan
        if ml_over is not None and ml_under is not None and total_line is not None:
            inv_o = 1.0 / american_to_decimal(ml_over)
            inv_u = 1.0 / american_to_decimal(ml_under)
            p_over = inv_o / (inv_o + inv_u)
        rows.append({
            "date": pd.Timestamp(event["date"]).tz_localize(None),
            "home_team": teams["home"], "away_team": teams["away"],
            "ml_home": ml_h, "ml_draw": ml_d, "ml_away": ml_a,
            "p_home": probs[0], "p_draw": probs[1], "p_away": probs[2],
            "total_line": float(total_line) if total_line is not None else np.nan,
            "p_over": p_over,
            "overround": float(inv.sum()),
            "provider": ((odds_entry.get("provider") or {}).get("displayName")
                         or (odds_entry.get("provider") or {}).get("name", "?")),
        })
    return pd.DataFrame(rows)


def fetch(dates: str = GROUP_STAGE_DATES) -> pd.DataFrame:
    req = urllib.request.Request(SCOREBOARD_URL.format(dates=dates),
                                 headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    df = parse_scoreboard(payload)
    if not df.empty:
        df["fetched_at"] = pd.Timestamp.now()
    return df


def load_market(path=OUT_PATH) -> dict[tuple[str, str], dict]:
    """Parquet → {(heim, gast): {probs: [pH,pX,pA], total_line, p_over}} (Markt-Anker)."""
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    out = {}
    for r in df.itertuples(index=False):
        out[(r.home_team, r.away_team)] = {
            "probs": np.array([r.p_home, r.p_draw, r.p_away]),
            "total_line": float(r.total_line) if pd.notna(r.total_line) else None,
            "p_over": float(r.p_over) if pd.notna(r.p_over) else None,
        }
    return out


def run() -> None:
    print("=== Ingest: WM-2026-Marktquoten (ESPN/DraftKings) ===")
    df = fetch()
    if df.empty:
        print("  [warn] keine Quoten gefunden — Datei nicht überschrieben.")
        return
    from wm2026_groups import ALL_TEAMS
    unknown = sorted((set(df["home_team"]) | set(df["away_team"])) - set(ALL_TEAMS))
    if unknown:
        print(f"  [warn] Teams nicht im Draw (Schreibweise prüfen): {unknown}")
    df.to_parquet(OUT_PATH, index=False)
    print(f"  {len(df)} Spiele mit Quoten → {OUT_PATH}")
    print(f"  Ø Overround: {df['overround'].mean():.3f}  | Anbieter: "
          f"{df['provider'].mode().iat[0]}")


if __name__ == "__main__":
    run()
