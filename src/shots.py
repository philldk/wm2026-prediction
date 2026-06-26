"""
Torschuss-Ranking: Welches Land hat den Spieler mit den meisten Torschüssen?

Quelle: FBref-Saison-Schussstatistik (``player_season_raw.parquet``, Stat-Typ
``shooting``) aus den Big-5-Klubligen + WM/EM — Spalten ``Standard_Sh`` (Schüsse)
und ``Standard_SoT`` (Schüsse aufs Tor). Die FBref-Klubdaten führen die Nation als
FIFA-3-Letter-Code (ENG/BRA/…) → Übersetzung in martj42-Ländernamen über die
bestehende Brücke aus ``src/ingest/id_mapping.py``.

Spieler, die in einer Saison für mehrere Klubs aufliefen (Wintertransfer), werden
über (Spieler, Nation, Geburtsjahr) aggregiert. Default: nur Spieler der 48
WM-2026-Teilnehmer, aktuellste Saison im Datenbestand.

⚠️ Bekannter Kompromiss (wie in id_mapping): Namensgleiche mit gleicher Nation und
gleichem Geburtsjahr kollabieren auf eine Zeile (z. B. die beiden „Vitinha", POR/2000).

CLI:  python -m src.shots [--season 2025-2026] [--metric sh|sot] [--all] [--top 15]
      python main.py topshots
"""
from __future__ import annotations

import argparse

import pandas as pd

from src import config
from src.ingest.id_mapping import FIFA_CODE_TO_COUNTRY

METRIC_COLS = {"sh": "Standard_Sh", "sot": "Standard_SoT"}


def load_shooting() -> pd.DataFrame:
    df = pd.read_parquet(config.PROCESSED_DIR / "player_season_raw.parquet")
    return df[df["__stat_type"] == "shooting"].copy()


def _nation_to_country(nation: str) -> str:
    return FIFA_CODE_TO_COUNTRY.get(nation, nation)


def top_shooters(
    shooting: pd.DataFrame,
    season: str | None = None,
    wc_only: bool = True,
    metric: str = "sh",
) -> pd.DataFrame:
    """
    Aggregiert Torschüsse je Spieler → absteigend sortierte Tabelle
    (player, country, teams, shots, shots_on_target).
    """
    if metric not in METRIC_COLS:
        raise ValueError(f"metric muss eines von {sorted(METRIC_COLS)} sein, nicht {metric!r}")
    df = shooting.dropna(subset=["player", "nation"]).copy()
    if season is None:
        season = str(df["__season"].max())          # aktuellste Saison im Bestand
    df = df[df["__season"].astype(str) == season]
    df["shots"] = pd.to_numeric(df["Standard_Sh"], errors="coerce").fillna(0.0)
    df["shots_on_target"] = pd.to_numeric(df["Standard_SoT"], errors="coerce").fillna(0.0)

    agg = (df.groupby(["player", "nation", "born"], dropna=False)
             .agg(shots=("shots", "sum"),
                  shots_on_target=("shots_on_target", "sum"),
                  teams=("team", lambda t: " / ".join(dict.fromkeys(t.dropna()))))
             .reset_index())
    agg["country"] = agg["nation"].map(_nation_to_country)

    if wc_only:
        from wm2026_groups import ALL_TEAMS
        agg = agg[agg["country"].isin(set(ALL_TEAMS))]

    sort_col = "shots" if metric == "sh" else "shots_on_target"
    agg = agg.sort_values([sort_col, "shots_on_target", "shots"],
                          ascending=False, kind="stable").reset_index(drop=True)
    agg.attrs["season"] = season
    return agg[["player", "country", "teams", "shots", "shots_on_target"]]


def top_country(table: pd.DataFrame) -> tuple[str, str, float]:
    """→ (Land, Spieler, Wert der Top-Zeile) — das Land mit dem schussstärksten Spieler."""
    if table.empty:
        raise ValueError("Schuss-Tabelle ist leer — Saison/Filter prüfen.")
    r = table.iloc[0]
    return str(r["country"]), str(r["player"]), float(r["shots"])


def run(season: str | None = None, metric: str = "sh",
        wc_only: bool = True, top: int = 15) -> None:
    label = "Torschüsse" if metric == "sh" else "Schüsse aufs Tor"
    table = top_shooters(load_shooting(), season=season, wc_only=wc_only, metric=metric)
    season_str = table.attrs.get("season", season or "?")
    scope = "nur WM-2026-Teilnehmer" if wc_only else "alle Nationen"
    print(f"WM 2026 — {label} je Spieler (FBref, Saison {season_str}, {scope})\n")
    if table.empty:
        print("  Keine Daten für diese Auswahl.")
        return
    print(f"  {'#':>2}  {'Spieler':<24} {'Land':<16} {'Schüsse':>8} {'aufs Tor':>9}  Verein")
    for rank, r in enumerate(table.head(top).itertuples(index=False), 1):
        print(f"  {rank:>2}  {r.player:<24} {r.country:<16} {r.shots:>8.0f} "
              f"{r.shots_on_target:>9.0f}  {r.teams}")
    land, spieler, wert = top_country(table)
    print(f"\n🎯  Land mit dem schussstärksten Spieler: {land} — "
          f"{spieler} ({wert:.0f} {label}, Saison {season_str})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Torschuss-Ranking (FBref-Saisondaten)")
    ap.add_argument("--season", default=None, help="z. B. 2025-2026 (Default: aktuellste)")
    ap.add_argument("--metric", choices=sorted(METRIC_COLS), default="sh",
                    help="sh=Torschüsse (Default), sot=Schüsse aufs Tor")
    ap.add_argument("--all", action="store_true", help="alle Nationen statt nur WM-Teams")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    run(season=args.season, metric=args.metric, wc_only=not args.all, top=args.top)


if __name__ == "__main__":
    main()
