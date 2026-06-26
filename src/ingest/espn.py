"""
Ingest: Länderspiel-Aufstellungen über das offene ESPN-JSON-API.

Die schnellen JSON-APIs (FotMob, Sofascore) sind anti-bot-gesperrt; **ESPN** ist offen,
ohne Cloudflare, und deckt ALLE Länderspiel-Wettbewerbe ab (WM, EM, Nations League,
WM-Quali aller Konföderationen, Copa América, AFCON, Freundschaftsspiele). Das schließt
die zentrale Daten-Lücke: **breite Per-Match-Start-XI für Länderspiele** (StatsBomb deckt
nur ~230 Turnierspiele). Damit bekommt die neuronale Stufe 1 (Konzept §4) ein echtes
Trainingsset.

Endpunkte:
  scoreboard/{slug}?dates=YYYYMMDD-YYYYMMDD   → Spiele (Datum, Teams, Ergebnis, neutral)
  summary?event={id}                          → rosters mit Start-XI + Position

Resümierbar: ein Parquet je Event in data/raw/espn/. Ausgabe:
  data/processed/espn_lineups.parquet, espn_matches.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).parent.parent.parent))
from src import config

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
ESPN_RAW = config.RAW_DIR / "espn"
EVENT_DIR = ESPN_RAW / "events"
EVENT_DIR.mkdir(parents=True, exist_ok=True)

# Internationale Männer-Wettbewerbe (ESPN-League-Slugs)
SLUGS = [
    "fifa.world", "uefa.euro", "uefa.nations", "conmebol.america",
    "caf.nations", "afc.asian", "concacaf.nations", "concacaf.gold",
    "fifa.worldq.uefa", "fifa.worldq.conmebol", "fifa.worldq.concacaf",
    "fifa.worldq.afc", "fifa.worldq.caf", "fifa.worldq.ofc",
    "fifa.friendly", "fifa.confederations",
]
REQUEST_DELAY = 0.3
YEAR_START = 2014
YEAR_END = 2026


def _get(url: str, retries: int = 3) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read())
        except Exception as e:
            if attempt == retries:
                return None
            time.sleep(0.5 * attempt)
    return None


def _quarters(year: int) -> list[tuple[str, str]]:
    return [(f"{year}0101", f"{year}0331"), (f"{year}0401", f"{year}0630"),
            (f"{year}0701", f"{year}0930"), (f"{year}1001", f"{year}1231")]


def scoreboard(slug: str, start: str, end: str) -> list[dict]:
    """Abgeschlossene Spiele eines Slugs im Zeitfenster → Match-Metadaten."""
    j = _get(f"{ESPN_BASE}/{slug}/scoreboard?dates={start}-{end}")
    if not j:
        return []
    out = []
    for e in j.get("events", []):
        try:
            comp = e["competitions"][0]
            if not e["status"]["type"]["completed"]:
                continue
            cs = {c["homeAway"]: c for c in comp["competitors"]}
            home, away = cs.get("home"), cs.get("away")
            if not home or not away:
                continue
            out.append({
                "event_id": e["id"], "slug": slug, "date": e["date"],
                "home_team": home["team"]["displayName"], "away_team": away["team"]["displayName"],
                "home_score": int(home.get("score", 0)), "away_score": int(away.get("score", 0)),
                "neutral": bool(comp.get("neutralSite") or False),
            })
        except (KeyError, ValueError, TypeError):
            continue
    return out


def event_lineup(slug: str, event_id: str) -> list[dict]:
    """Start-XI + Position je Team aus dem summary-Endpunkt."""
    j = _get(f"{ESPN_BASE}/{slug}/summary?event={event_id}")
    if not j or not j.get("rosters"):
        return []
    rows = []
    for team in j["rosters"]:
        tname = team.get("team", {}).get("displayName")
        for p in team.get("roster", []):
            ath = p.get("athlete", {})
            rows.append({
                "team": tname,
                "player_name": ath.get("displayName"),
                "position": (p.get("position") or {}).get("abbreviation"),
                "is_starter": bool(p.get("starter")),
            })
    return rows


def scrape_event(meta: dict) -> None:
    """Eine Partie (Meta + Aufstellung) als Parquet cachen (resümierbar)."""
    out = EVENT_DIR / f"{meta['event_id']}.parquet"
    if out.exists() and config.RESUME:
        return
    lineup = event_lineup(meta["slug"], meta["event_id"])
    if not lineup:
        return
    df = pd.DataFrame(lineup)
    for k, v in meta.items():
        df[k] = v
    df.to_parquet(out, index=False)


def run(year_start: int = YEAR_START, year_end: int = YEAR_END) -> None:
    print("=== ESPN: Länderspiel-Aufstellungen ===")
    total = 0
    for slug in SLUGS:
        n_slug = 0
        for year in range(year_start, year_end + 1):
            for start, end in _quarters(year):
                events = scoreboard(slug, start, end)
                time.sleep(REQUEST_DELAY)
                for meta in events:
                    scrape_event(meta)
                    time.sleep(REQUEST_DELAY)
                n_slug += len(events)
        total += n_slug
        print(f"  {slug:<22} {n_slug} Spiele")
    print(f"  Summe: {total} Spiel-Abfragen. Cache: {len(list(EVENT_DIR.glob('*.parquet')))} Events.")


def consolidate() -> None:
    print("=== ESPN: Konsolidierung ===")
    files = sorted(EVENT_DIR.glob("*.parquet"))
    if not files:
        print("  keine Events.")
        return
    full = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    full["date"] = pd.to_datetime(full["date"]).dt.tz_localize(None)
    lineups = full[["event_id", "date", "slug", "team", "player_name", "position", "is_starter"]]
    lineups.to_parquet(config.PROCESSED_DIR / "espn_lineups.parquet", index=False)
    meta = full.drop_duplicates("event_id")[
        ["event_id", "date", "slug", "home_team", "away_team", "home_score", "away_score", "neutral"]
    ].reset_index(drop=True)
    meta.to_parquet(config.PROCESSED_DIR / "espn_matches.parquet", index=False)
    print(f"  espn_lineups.parquet: {len(lineups):,} Zeilen")
    print(f"  espn_matches.parquet: {len(meta):,} Spiele "
          f"({meta['date'].dt.year.min()}–{meta['date'].dt.year.max()})")


def main() -> None:
    ap = argparse.ArgumentParser(description="ESPN-Länderspiel-Aufstellungs-Ingest")
    ap.add_argument("command", nargs="?", default="full", choices=["run", "consolidate", "full"])
    ap.add_argument("--from-year", type=int, default=YEAR_START)
    ap.add_argument("--to-year", type=int, default=YEAR_END)
    args = ap.parse_args()
    if args.command in ("run", "full"):
        run(args.from_year, args.to_year)
    if args.command in ("consolidate", "full"):
        consolidate()


if __name__ == "__main__":
    main()
