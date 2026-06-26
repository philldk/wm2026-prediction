"""
Schritt B (Konzept §11.4): StatsBomb-Open-Data-Ingest (Event-Daten + xG).

Liefert das beste FREIE Spieler-Signal für große Turniere (WM 2018/2022, EM 2020/2024):
  - **Schuss-xG** pro Spieler/Spiel  → ``statsbomb_xg.parquet``
  - **Aufstellungen** (Start-XI, Position, Minuten ~)  → ``statsbomb_lineups.parquet``

Quelle: ``statsbombpy`` (frei, GitHub-Open-Data, kein Cloudflare). Gentle + RESÜMIERBAR:
jede Partie wird als eigene Parquet-Datei gecacht; vorhandene werden übersprungen.

CLI:
    python -m src.ingest.statsbomb competitions      # auflösbare Wettbewerbe zeigen
    python -m src.ingest.statsbomb run [--limit N]   # scrapen (N Spiele/Wettbewerb zum Test)
    python -m src.ingest.statsbomb consolidate       # Einzeldateien → breite Tabellen
    python -m src.ingest.statsbomb full              # run + consolidate (alle Wettbewerbe)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).parent.parent.parent))
from src import config

SB_RAW = config.RAW_DIR / "statsbomb"
LINEUP_DIR = SB_RAW / "lineups"
SHOT_DIR = SB_RAW / "shots"
for _d in (LINEUP_DIR, SHOT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MATCH_DELAY_SECONDS = 0.4  # GitHub-Open-Data: kein hartes Limit, trotzdem höflich


# --------------------------------------------------------------------------- #
# Wettbewerbe auflösen
# --------------------------------------------------------------------------- #
def resolve_competitions() -> pd.DataFrame:
    """Whitelist (config.STATSBOMB_WANTED) → comp/season-IDs."""
    from statsbombpy import sb
    comps = sb.competitions()
    wanted = set(config.STATSBOMB_WANTED)
    sel = comps[comps.apply(
        lambda r: (r["competition_name"], str(r["season_name"])) in wanted, axis=1)]
    return sel[["competition_id", "season_id", "competition_name", "season_name"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Parsing-Helfer
# --------------------------------------------------------------------------- #
def _parse_clock(value: str | None) -> float | None:
    """'64:10' → 64.17 Minuten."""
    if not isinstance(value, str) or ":" not in value:
        return None
    mm, ss = value.split(":")[:2]
    try:
        return int(mm) + int(ss) / 60.0
    except ValueError:
        return None


def _clean_str(value) -> str | None:
    """Nicht-leeren String zurückgeben, sonst None (NaN-sicher — float('nan') ist truthy!)."""
    return value if isinstance(value, str) and value.strip() else None


def _is_starter(positions: list[dict]) -> bool:
    return any(p.get("start_reason") == "Starting XI" for p in positions or [])


def _first_position(positions: list[dict]) -> str | None:
    return positions[0]["position"] if positions else None


def _approx_minutes(positions: list[dict], full_match: float = 90.0) -> float:
    """Näherung der Spielminuten (ignoriert Nachspielzeit/Verlängerung)."""
    total = 0.0
    for p in positions or []:
        f = _parse_clock(p.get("from"))
        if f is None:
            continue
        t = _parse_clock(p.get("to"))
        total += max(0.0, (t if t is not None else full_match) - f)
    return round(total, 1)


# --------------------------------------------------------------------------- #
# Eine Partie scrapen (resümierbar)
# --------------------------------------------------------------------------- #
def _lineup_rows(match_id: int, comp: str, season: str) -> pd.DataFrame:
    from statsbombpy import sb
    lineups = sb.lineups(match_id=match_id)
    rows = []
    for team, df in lineups.items():
        for r in df.itertuples(index=False):
            positions = getattr(r, "positions", []) or []
            full = _clean_str(getattr(r, "player_name", None))
            nickname = _clean_str(getattr(r, "player_nickname", None))
            rows.append({
                "match_id": match_id, "competition": comp, "season": season,
                "team": team,
                "sb_player_id": getattr(r, "player_id", None),
                "player_name": nickname or full,
                "full_name": full,
                "country": _clean_str(getattr(r, "country", None)),
                "jersey_number": getattr(r, "jersey_number", None),
                "is_starter": _is_starter(positions),
                "position": _first_position(positions),
                "minutes_approx": _approx_minutes(positions),
            })
    return pd.DataFrame(rows)


def _shot_rows(match_id: int, comp: str, season: str) -> pd.DataFrame:
    from statsbombpy import sb
    events = sb.events(match_id=match_id)
    shots = events[events["type"] == "Shot"].copy()
    if shots.empty:
        return pd.DataFrame(columns=["match_id", "competition", "season", "team", "player", "xg"])
    out = pd.DataFrame({
        "match_id": match_id, "competition": comp, "season": season,
        "team": shots["team"], "player": shots["player"],
        "minute": shots.get("minute"), "period": shots.get("period"),
        "xg": shots["shot_statsbomb_xg"], "outcome": shots["shot_outcome"],
    })
    out["is_goal"] = out["outcome"] == "Goal"
    return out.reset_index(drop=True)


def scrape_match(match_id: int, comp: str, season: str) -> None:
    """Lineups + Schüsse einer Partie cachen (überspringt vorhandene)."""
    tag = f"{comp}_{season}_{match_id}".replace(" ", "").replace("/", "-")
    lu_path = LINEUP_DIR / f"{tag}.parquet"
    sh_path = SHOT_DIR / f"{tag}.parquet"
    if lu_path.exists() and sh_path.exists() and config.RESUME:
        return
    try:
        if not lu_path.exists():
            _lineup_rows(match_id, comp, season).to_parquet(lu_path, index=False)
        if not sh_path.exists():
            _shot_rows(match_id, comp, season).to_parquet(sh_path, index=False)
    except Exception as e:  # robuster Langlauf: eine fehlerhafte Partie stoppt nicht alles
        print(f"    [FEHLER] match {match_id} ({comp} {season}): {type(e).__name__}: {e}")


def scrape_competition(comp_id: int, season_id: int, comp: str, season: str, limit: int | None = None) -> int:
    from statsbombpy import sb
    matches = sb.matches(competition_id=comp_id, season_id=season_id)
    match_ids = matches["match_id"].astype(int).tolist()
    if limit is not None:
        match_ids = match_ids[:limit]
    print(f"  {comp} {season}: {len(match_ids)} Partien")
    for i, mid in enumerate(match_ids, 1):
        scrape_match(mid, comp, season)
        if i % 10 == 0:
            print(f"    {i}/{len(match_ids)} ...")
        time.sleep(MATCH_DELAY_SECONDS)
    return len(match_ids)


# --------------------------------------------------------------------------- #
# Konsolidierung
# --------------------------------------------------------------------------- #
def scrape_match_meta() -> pd.DataFrame:
    """Speichert Spiel-Metadaten (Heim/Gast/Ergebnis/Datum) → statsbomb_matches.parquet."""
    from statsbombpy import sb
    comps = resolve_competitions()
    frames = []
    for r in comps.itertuples(index=False):
        m = sb.matches(competition_id=r.competition_id, season_id=r.season_id)
        keep = m[["match_id", "match_date", "home_team", "away_team", "home_score", "away_score"]].copy()
        keep["competition"] = r.competition_name
        keep["season"] = str(r.season_name)
        keep["neutral"] = True   # WM/EM an neutralen Spielorten (Gastgeber-Effekt separat)
        frames.append(keep)
    full = pd.concat(frames, ignore_index=True)
    full["match_date"] = pd.to_datetime(full["match_date"])
    out = config.PROCESSED_DIR / "statsbomb_matches.parquet"
    full.to_parquet(out, index=False)
    print(f"  statsbomb_matches.parquet: {len(full):,} Spiele")
    return full


def _consolidate(src_dir: Path, out_name: str) -> pd.DataFrame:
    files = sorted(src_dir.glob("*.parquet"))
    if not files:
        print(f"  keine Dateien in {src_dir}")
        return pd.DataFrame()
    full = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    out = config.PROCESSED_DIR / out_name
    full.to_parquet(out, index=False)
    print(f"  {out_name}: {len(full):,} Zeilen aus {len(files)} Partien")
    return full


def consolidate() -> None:
    print("=== StatsBomb: Konsolidierung ===")
    _consolidate(LINEUP_DIR, "statsbomb_lineups.parquet")
    _consolidate(SHOT_DIR, "statsbomb_xg.parquet")
    scrape_match_meta()


# --------------------------------------------------------------------------- #
# Orchestrierung / CLI
# --------------------------------------------------------------------------- #
def run(limit: int | None = None) -> None:
    print("=== StatsBomb: Ingest (Event-Daten + xG) ===")
    comps = resolve_competitions()
    if comps.empty:
        print("  Keine konfigurierten Wettbewerbe in den Open Data gefunden.")
        return
    for r in comps.itertuples(index=False):
        scrape_competition(r.competition_id, r.season_id, r.competition_name, str(r.season_name), limit=limit)


def main() -> None:
    parser = argparse.ArgumentParser(description="StatsBomb-Open-Data-Ingest")
    parser.add_argument("command", nargs="?", default="full",
                        choices=["competitions", "run", "consolidate", "matchmeta", "full"])
    parser.add_argument("--limit", type=int, default=None,
                        help="Max. Partien je Wettbewerb (zum Testen)")
    args = parser.parse_args()

    if args.command == "competitions":
        print(resolve_competitions().to_string(index=False))
    elif args.command == "run":
        run(limit=args.limit)
    elif args.command == "consolidate":
        consolidate()
    elif args.command == "matchmeta":
        scrape_match_meta()
    else:  # full
        run(limit=args.limit)
        consolidate()


if __name__ == "__main__":
    main()
