"""
Zentrale Konfiguration für die WM-2026-Prediction-Pipeline.
"""
import sys
from pathlib import Path

# Windows-Konsole (cp1252) auf UTF-8 umstellen, damit Sonderzeichen nicht crashen.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

# --- Pfade ---
ROOT          = Path(__file__).parent.parent
DATA_DIR      = ROOT / "data"
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR     = DATA_DIR / "cache"          # soccerdata-Cache
OUTPUT_DIR    = ROOT / "outputs"

for _d in (RAW_DIR, PROCESSED_DIR, CACHE_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Scraping-Verhalten (free-only: gentle, um IP-Sperren zu vermeiden) ---
REQUEST_DELAY_SECONDS = 5      # Mindestpause zwischen FBref-Requests
MAX_RETRIES           = 3
RESUME                = True   # bereits gescrapte Teile überspringen

# --- Datenumfang (ENTSCHIEDEN: breit) ---
# Klub-Ligen, aus denen Spieler-Saison-Stats gezogen werden.
# Hinweis: soccerdata-FBref unterstützt standardmäßig nur die "Big 5".
# Weitere Ligen (POR, NED, ...) erfordern Custom-Configs (data/cache/config/league_dict.json).
CLUB_LEAGUES = [
    "ENG-Premier League",
    "ESP-La Liga",
    "ITA-Serie A",
    "GER-Bundesliga",
    "FRA-Ligue 1",
]

# Internationale Wettbewerbe mit detaillierten FBref-Spielerstats (Standard-Support).
# Copa América / Nations League / Quali sind in FBref vorhanden, aber nicht im
# soccerdata-Default — die breite Länderspiel-Abdeckung liefert stattdessen der
# martj42-Ergebnis-/Torschützen-Datensatz (src/ingest/results.py).
INTERNATIONAL_COMPS = [
    "INT-World Cup",
    "INT-European Championship",
]

# Saison-Spannweite (FBref-Format: Startjahr der Saison)
SEASON_START = 2015
SEASON_END   = 2026          # aktuelle Saison

# StatsBomb-Open-Wettbewerbe (Event-Daten + xG).
# Breites Männer-Set: Länderspiel-Turniere (direktes Match-Signal) + elitenahe Klub-
# Vollsaisons & Messi-Teildaten (speisen den Player-Encoder, Konzept §4 Stufe 1).
# Nur diese (Wettbewerb, Saison)-Paare werden gezogen (~1.339 Spiele mit Aufstellung+xG).
STATSBOMB_COMPETITIONS = ["FIFA World Cup", "UEFA Euro", "Copa America",
                          "African Cup of Nations", "La Liga", "Ligue 1",
                          "Premier League", "1. Bundesliga"]
STATSBOMB_WANTED: list[tuple[str, str]] = [
    # --- Länderspiel-Turniere (Match-Modell) ---
    ("FIFA World Cup", "2018"), ("FIFA World Cup", "2022"),
    ("UEFA Euro", "2020"), ("UEFA Euro", "2024"),
    ("Copa America", "2024"), ("African Cup of Nations", "2023"),
    # --- Klub (Player-Encoder): Vollsaisons + Messi-/Eliten-Teildaten ---
    ("La Liga", "2015/2016"), ("La Liga", "2016/2017"), ("La Liga", "2017/2018"),
    ("La Liga", "2018/2019"), ("La Liga", "2019/2020"), ("La Liga", "2020/2021"),
    ("Ligue 1", "2021/2022"), ("Ligue 1", "2022/2023"),
    ("Premier League", "2015/2016"), ("1. Bundesliga", "2023/2024"),
]

# --- Modell-Defaults ---
FEATURE_TIME_DECAY_HALFLIFE_DAYS = 365   # Form-Gewichtung (Features)
# Dixon-Coles-Halbwertszeit — auf Validierung (2022–2024) getunt (src/ensemble.py).
# Re-Tuning mit aktualisiertem Datenstand (2026-06): 1460 Tage bestes Val-RPS.
DC_HALFLIFE_DAYS = 1460
# Match-Importance-Gewichte (Ley et al. 2019) — auf Val getunt: Abwertung von
# Freundschaftsspielen bringt auf Länderspiel-Val KEINEN Gewinn → neutral lassen.
DC_FRIENDLY_WEIGHT = 1.0   # Gewicht für Freundschaftsspiele (1.0 = aus)
DC_TIER1_BOOST = 1.0       # Gewicht für Endrunden (WM/Kontinentalturniere)
# DC+ELO-Ensemble (Produktionsmodell): p = w·p_DC + (1−w)·p_ELO, dann Temperatur T.
# Auf Val getunt, auf Test bestätigt (RPS 0.1632 < DC allein 0.1645). Siehe src/ensemble.py.
DC_BLEND_WEIGHT = 0.50
BLEND_TEMPERATURE = 1.05
# Markt-Anker: p = (1−w)·p_Modell + w·p_Markt für Spiele mit gescrapten Quoten
# (src/ingest/wc_odds.py). Auf Klub-Quoten validiert: gegen Pinnacle-CLOSING ist sogar
# w=1.0 optimal (RPS 0.190 vs 0.205 Modell); für frühe Soft-Book-Linien (DraftKings,
# Tage vor Anpfiff) konservativer 0.85.
MARKET_BLEND_WEIGHT = 0.85
RANDOM_SEED = 42
