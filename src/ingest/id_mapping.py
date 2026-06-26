"""
Schritt C (Konzept §11.4): Kanonisches ``player_id``-Mapping.

Führt denselben Spieler über mehrere Quellen zu EINER kanonischen ``player_id`` zusammen:

  - **goalscorers** (martj42)  — breiteste Länderspiel-Abdeckung (15k Torschützen seit 1916).
    Liefert die Basis-Registry: kanonische ID je (normalisierter Name, Nation).
  - **FBref** (player_season)  — Per-90-Stats + Geburtsjahr + Position + Klub.
    Wird per Fuzzy-Matching (rapidfuzz) innerhalb derselben Nation in die Registry gemappt;
    unbekannte Spieler (z. B. Abwehrspieler ohne Länderspiel-Tor) erzeugen neue Einträge.
  - **StatsBomb** (lineups, optional) — Aufstellungen großer Turniere; analog gemappt.

Identitäts-Strategie (frei, ohne kommerzielle IDs):
  1. Namen mit ``Unidecode`` normalisieren (Akzente, Sonderzeichen, Groß/Klein).
  2. Nation als harten Block-Schlüssel nutzen (Alias-Tabelle für FBref↔martj42-Differenzen).
  3. Innerhalb der Nation per ``rapidfuzz`` fuzzy matchen, Schwelle ``MATCH_THRESHOLD``.
  4. Geburtsjahr/Position aus FBref anreichern, wo vorhanden.

⚠️ Ohne Geburtsdatum in den goalscorers-Daten kollabieren zwei reale Spieler mit
   identischem Namen + Nation auf eine ID — seltener, dokumentierter Kompromiss.

Ausgabe (data/processed/):
  - ``players.parquet``       kanonische Registry (eine Zeile je player_id)
  - ``player_id_map.parquet`` Rückverweis Quelle→kanonische ID
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process
from unidecode import unidecode

sys.path.append(str(Path(__file__).parent.parent.parent))
from src import config

MATCH_THRESHOLD = 86.0  # rapidfuzz WRatio-Schwelle für einen sicheren Treffer
FBREF_PLAYER_SEASON_DIR = config.RAW_DIR / "fbref" / "player_season"

# FBref-Nation (Volltext) → martj42-Teamname (nur Differenzen; sonst identisch übernommen).
# Betrifft v. a. die INT-Turnierdaten, die Ländernamen ausschreiben.
COUNTRY_ALIASES: dict[str, str] = {
    "IR Iran": "Iran",
    "Korea Republic": "South Korea",
    "Korea DPR": "North Korea",
    "China PR": "China",
    "Czechia": "Czech Republic",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Congo DR": "DR Congo",
    "Cabo Verde": "Cape Verde",
    "Bosnia": "Bosnia and Herzegovina",
    "United States of America": "United States",
    "USA": "United States",
    # ESPN-Schreibweisen
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Cape Verde Islands": "Cape Verde",
    "St. Kitts and Nevis": "Saint Kitts and Nevis",
    "St. Lucia": "Saint Lucia",
    "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines",
    "Korea Republic": "South Korea",
    "Korea DPR": "North Korea",
    "China PR": "China",
}

# FBref-KLUB-Daten geben die Nation als 3-Buchstaben-FIFA-Code an (ENG, BRA, ...).
# Brücke zu den martj42-Vollnamen — sonst matchen Klubspieler NIE auf Länderspiel-Torschützen.
# Werte sind exakt auf die goalscorers-Schreibweise abgestimmt.
FIFA_CODE_TO_COUNTRY: dict[str, str] = {
    "AFG": "Afghanistan", "ALB": "Albania", "ALG": "Algeria", "AND": "Andorra",
    "ANG": "Angola", "ARG": "Argentina", "ARM": "Armenia", "ATG": "Antigua and Barbuda",
    "AUS": "Australia", "AUT": "Austria", "AZE": "Azerbaijan", "BAN": "Bangladesh",
    "BDI": "Burundi", "BEL": "Belgium", "BEN": "Benin", "BER": "Bermuda",
    "BFA": "Burkina Faso", "BIH": "Bosnia and Herzegovina", "BLR": "Belarus", "BOL": "Bolivia",
    "BRA": "Brazil", "BRB": "Barbados", "BUL": "Bulgaria", "CAN": "Canada",
    "CGO": "Congo", "CHA": "Chad", "CHI": "Chile", "CHN": "China",
    "CIV": "Ivory Coast", "CMR": "Cameroon", "COD": "DR Congo", "COL": "Colombia",
    "COM": "Comoros", "CPV": "Cape Verde", "CRC": "Costa Rica", "CRO": "Croatia",
    "CTA": "Central African Republic", "CUB": "Cuba", "CUW": "Curaçao", "CYP": "Cyprus",
    "CZE": "Czech Republic", "DEN": "Denmark", "DOM": "Dominican Republic", "ECU": "Ecuador",
    "EGY": "Egypt", "ENG": "England", "EQG": "Equatorial Guinea", "ERI": "Eritrea",
    "ESP": "Spain", "EST": "Estonia", "FIN": "Finland", "FRA": "France",
    "FRO": "Faroe Islands", "GAB": "Gabon", "GAM": "Gambia", "GEO": "Georgia",
    "GER": "Germany", "GHA": "Ghana", "GLP": "Guadeloupe", "GNB": "Guinea-Bissau",
    "GRE": "Greece", "GRN": "Grenada", "GUA": "Guatemala", "GUF": "French Guiana",
    "GUI": "Guinea", "HAI": "Haiti", "HON": "Honduras", "HUN": "Hungary",
    "IDN": "Indonesia", "IRL": "Republic of Ireland", "IRN": "Iran", "IRQ": "Iraq",
    "ISL": "Iceland", "ISR": "Israel", "ITA": "Italy", "JAM": "Jamaica",
    "JOR": "Jordan", "JPN": "Japan", "KAZ": "Kazakhstan", "KEN": "Kenya",
    "KOR": "South Korea", "KSA": "Saudi Arabia", "KVX": "Kosovo", "LAO": "Laos",
    "LBR": "Liberia", "LBY": "Libya", "LIB": "Lebanon", "LIE": "Liechtenstein",
    "LTU": "Lithuania", "LUX": "Luxembourg", "LVA": "Latvia", "MAD": "Madagascar",
    "MAR": "Morocco", "MAS": "Malaysia", "MDA": "Moldova", "MEX": "Mexico",
    "MKD": "North Macedonia", "MLI": "Mali", "MLT": "Malta", "MNE": "Montenegro",
    "MOZ": "Mozambique", "MRI": "Mauritius", "MSR": "Montserrat", "MTN": "Mauritania",
    "MTQ": "Martinique", "NCL": "New Caledonia", "NED": "Netherlands", "NGA": "Nigeria",
    "NIG": "Niger", "NIR": "Northern Ireland", "NOR": "Norway", "NZL": "New Zealand",
    "PAN": "Panama", "PAR": "Paraguay", "PER": "Peru", "PHI": "Philippines",
    "PLE": "Palestine", "POL": "Poland", "POR": "Portugal", "PRK": "North Korea",
    "PUR": "Puerto Rico", "QAT": "Qatar", "REU": "Réunion", "ROU": "Romania",
    "RSA": "South Africa", "RUS": "Russia", "SCO": "Scotland", "SEN": "Senegal",
    "SKN": "Saint Kitts and Nevis", "SLE": "Sierra Leone", "SLV": "El Salvador",
    "SMR": "San Marino", "SRB": "Serbia", "SUI": "Switzerland", "SUR": "Suriname",
    "SVK": "Slovakia", "SVN": "Slovenia", "SWE": "Sweden", "SYR": "Syria",
    "TAN": "Tanzania", "THA": "Thailand", "TOG": "Togo", "TRI": "Trinidad and Tobago",
    "TUN": "Tunisia", "TUR": "Turkey", "UAE": "United Arab Emirates", "UGA": "Uganda",
    "UKR": "Ukraine", "URU": "Uruguay", "USA": "United States", "UZB": "Uzbekistan",
    "VEN": "Venezuela", "WAL": "Wales", "ZAM": "Zambia", "ZIM": "Zimbabwe",
}


def normalize_name(name: str) -> str:
    """Akzente entfernen, lowercase, Interpunktion → Leerzeichen, Whitespace kollabieren."""
    if not isinstance(name, str):
        return ""
    txt = unidecode(name).lower()
    txt = re.sub(r"[^a-z0-9]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def normalize_country(country: str) -> str:
    """FBref-Nation auf martj42-Schreibweise vereinheitlichen (3-Buchstaben-Code ODER Volltext)."""
    if not isinstance(country, str):
        return ""
    c = country.strip()
    if c in FIFA_CODE_TO_COUNTRY:           # Klub-Daten: ENG, BRA, ...
        return FIFA_CODE_TO_COUNTRY[c]
    return COUNTRY_ALIASES.get(c, c)        # INT-Daten: Volltext-Aliasse


def _canonical_id(name_norm: str, country_norm: str) -> str:
    """Deterministische, reproduzierbare ID aus (Nation, Name)."""
    c = re.sub(r"[^a-z0-9]+", "_", country_norm.lower()).strip("_") or "unknown"
    n = name_norm.replace(" ", "_") or "unknown"
    return f"{c}__{n}"


# --------------------------------------------------------------------------- #
# Kanonische Registry (in-memory, beim Aufbau)
# --------------------------------------------------------------------------- #
@dataclass
class PlayerRegistry:
    """Sammelt kanonische Spieler + Quell-Verweise während des Mappings."""

    players: dict[str, dict] = field(default_factory=dict)
    map_rows: list[dict] = field(default_factory=list)
    # country_norm -> list[(name_norm, player_id)]  für Fuzzy-Kandidatensuche
    _index: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    def _add_to_index(self, country_norm: str, name_norm: str, pid: str) -> None:
        self._index.setdefault(country_norm, []).append((name_norm, pid))

    def upsert(
        self,
        name: str,
        country: str,
        source: str,
        birth_year: int | None = None,
        primary_pos: str | None = None,
        source_extra: str = "",
    ) -> str:
        """Legt einen Spieler an oder ergänzt einen bestehenden; gibt die player_id zurück."""
        name_norm = normalize_name(name)
        country_norm = normalize_country(country)
        pid = _canonical_id(name_norm, country_norm)

        if pid not in self.players:
            self.players[pid] = {
                "player_id": pid,
                "name": name,
                "name_norm": name_norm,
                "country": country_norm,
                "birth_year": birth_year,
                "primary_pos": primary_pos,
                "sources": set(),
                "n_goals_intl": 0,
            }
            self._add_to_index(country_norm, name_norm, pid)
        else:
            rec = self.players[pid]
            if rec["birth_year"] is None and birth_year is not None:
                rec["birth_year"] = birth_year
            if rec["primary_pos"] is None and primary_pos:
                rec["primary_pos"] = primary_pos

        self.players[pid]["sources"].add(source)
        self.map_rows.append({
            "player_id": pid,
            "source": source,
            "source_name": name,
            "source_country": country_norm,
            "source_extra": source_extra,
        })
        return pid

    def fuzzy_link(
        self,
        name: str,
        country: str,
        source: str,
        birth_year: int | None = None,
        primary_pos: str | None = None,
        source_extra: str = "",
    ) -> tuple[str, bool]:
        """
        Versucht, (name, country) per Fuzzy-Matching auf einen bestehenden Spieler
        derselben Nation zu mappen. Kein Treffer → neuer Eintrag.

        Rückgabe: (player_id, matched?) — matched=False, wenn neu angelegt.
        """
        name_norm = normalize_name(name)
        country_norm = normalize_country(country)
        candidates = self._index.get(country_norm, [])

        if candidates:
            choices = [c[0] for c in candidates]
            hit = process.extractOne(
                name_norm, choices, scorer=fuzz.WRatio, score_cutoff=MATCH_THRESHOLD
            )
            if hit is not None:
                pid = candidates[hit[2]][1]
                rec = self.players[pid]
                if rec["birth_year"] is None and birth_year is not None:
                    rec["birth_year"] = birth_year
                if rec["primary_pos"] is None and primary_pos:
                    rec["primary_pos"] = primary_pos
                rec["sources"].add(source)
                self.map_rows.append({
                    "player_id": pid,
                    "source": source,
                    "source_name": name,
                    "source_country": country_norm,
                    "source_extra": source_extra,
                })
                return pid, True

        pid = self.upsert(name, country, source, birth_year, primary_pos, source_extra)
        return pid, False

    def to_frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        players = pd.DataFrame(self.players.values())
        if not players.empty:
            players["sources"] = players["sources"].apply(lambda s: ",".join(sorted(s)))
        return players, pd.DataFrame(self.map_rows)


# --------------------------------------------------------------------------- #
# Quellen einlesen
# --------------------------------------------------------------------------- #
def add_goalscorers(registry: PlayerRegistry, goalscorers: pd.DataFrame) -> None:
    """Basis-Registry aus den Länderspiel-Torschützen (own goals ausgeschlossen)."""
    scored = goalscorers[~goalscorers["own_goal"].astype(bool)]
    counts = (
        scored.groupby(["scorer", "team"], dropna=True)
        .size()
        .reset_index(name="goals")
    )
    for row in counts.itertuples(index=False):
        pid = registry.upsert(row.scorer, row.team, source="goalscorers",
                              source_extra="intl")
        registry.players[pid]["n_goals_intl"] += int(row.goals)
    print(f"  goalscorers: {len(counts):,} (Spieler×Nation)-Paare → {len(registry.players):,} kanonische IDs")


def _read_fbref_unique_players() -> pd.DataFrame:
    """Alle FBref-player_season-Parquets → eindeutige (player, nation, born, pos)."""
    frames = []
    for f in sorted(FBREF_PLAYER_SEASON_DIR.glob("*.parquet")):
        df = pd.read_parquet(f, columns=None)
        keep = [c for c in ("player", "nation", "born", "pos") if c in df.columns]
        if "player" not in keep or "nation" not in keep:
            continue
        frames.append(df[keep])
    if not frames:
        return pd.DataFrame(columns=["player", "nation", "born", "pos"])
    allp = pd.concat(frames, ignore_index=True).dropna(subset=["player", "nation"])
    # Pro (player, nation) den ersten nicht-leeren born/pos behalten.
    allp = allp.sort_values(["player", "nation"]).drop_duplicates(["player", "nation"], keep="first")
    return allp.reset_index(drop=True)


def add_fbref(registry: PlayerRegistry) -> dict[str, int]:
    """FBref-Spieler per Fuzzy-Matching in die Registry mappen."""
    fb = _read_fbref_unique_players()
    matched = created = 0
    for row in fb.itertuples(index=False):
        born = int(row.born) if pd.notna(getattr(row, "born", None)) else None
        pos = getattr(row, "pos", None)
        pos = pos if isinstance(pos, str) else None
        _, was_matched = registry.fuzzy_link(
            row.player, row.nation, source="fbref",
            birth_year=born, primary_pos=pos, source_extra="player_season",
        )
        matched += was_matched
        created += (not was_matched)
    stats = {"fbref_rows": len(fb), "matched": matched, "created": created}
    print(f"  fbref: {len(fb):,} eindeutige Spieler → {matched:,} gemappt, {created:,} neu angelegt")
    return stats


def add_statsbomb_lineups(registry: PlayerRegistry) -> dict[str, int]:
    """Optional: StatsBomb-Aufstellungen (falls statsbomb_lineups.parquet existiert)."""
    path = config.PROCESSED_DIR / "statsbomb_lineups.parquet"
    if not path.exists():
        return {"statsbomb_rows": 0, "matched": 0, "created": 0}
    lu = pd.read_parquet(path)
    name_col = "player_name" if "player_name" in lu.columns else "player"
    country_col = "country" if "country" in lu.columns else "team_name"
    if name_col not in lu.columns or country_col not in lu.columns:
        print("  statsbomb: erwartete Spalten fehlen → übersprungen")
        return {"statsbomb_rows": 0, "matched": 0, "created": 0}
    uniq = lu[[name_col, country_col]].dropna().drop_duplicates()
    matched = created = 0
    for row in uniq.itertuples(index=False):
        _, was_matched = registry.fuzzy_link(
            getattr(row, name_col), getattr(row, country_col), source="statsbomb",
            source_extra="lineup",
        )
        matched += was_matched
        created += (not was_matched)
    print(f"  statsbomb: {len(uniq):,} eindeutige Spieler → {matched:,} gemappt, {created:,} neu angelegt")
    return {"statsbomb_rows": len(uniq), "matched": matched, "created": created}


# --------------------------------------------------------------------------- #
# Orchestrierung
# --------------------------------------------------------------------------- #
def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== Schritt C: player_id-Mapping ===")
    goalscorers = pd.read_parquet(config.PROCESSED_DIR / "goalscorers.parquet")

    registry = PlayerRegistry()
    add_goalscorers(registry, goalscorers)
    add_fbref(registry)
    add_statsbomb_lineups(registry)

    players, id_map = registry.to_frames()
    players_out = config.PROCESSED_DIR / "players.parquet"
    map_out = config.PROCESSED_DIR / "player_id_map.parquet"
    players.to_parquet(players_out, index=False)
    id_map.to_parquet(map_out, index=False)

    n_multi = (players["sources"].str.contains(",")).sum() if not players.empty else 0
    print(f"\n  players.parquet:       {len(players):,} kanonische Spieler "
          f"({n_multi:,} aus ≥2 Quellen)")
    print(f"  player_id_map.parquet: {len(id_map):,} Quell-Verweise")
    print("Fertig.\n")
    return players, id_map


if __name__ == "__main__":
    run()
