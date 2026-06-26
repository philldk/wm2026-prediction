# WM 2026 Gruppen — OFFIZIELLER DRAW.
# 48 Teams in 12 Gruppen à 4. Gastgeber: United States (Gruppe D), Mexico (A), Canada (B).
#
# Quelle: ESPN (site.web.api.espn.com/.../fifa.world/standings?season=2026), abgeglichen
# über die tatsächlichen Gruppenphasen-Paarungen (72 Spiele → 12 disjunkte 4er-Gruppen).
# Team-Namen auf die martj42-Schreibweise normalisiert, damit das Dixon-Coles-Modell für
# JEDES der 48 Teams echte Ratings nutzt (verifiziert: alle 48 im Modell vorhanden):
#   Czechia→Czech Republic · Bosnia-Herzegovina→Bosnia and Herzegovina · Türkiye→Turkey
#   · Congo DR→DR Congo  (Curaçao/Cape Verde/Ivory Coast etc. bereits korrekt).

WM2026_GROUPS: dict[str, list[str]] = {
    "A": ["Mexico", "Czech Republic", "South Korea", "South Africa"],
    "B": ["Canada", "Bosnia and Herzegovina", "Switzerland", "Qatar"],
    "C": ["Brazil", "Scotland", "Haiti", "Morocco"],
    "D": ["United States", "Paraguay", "Turkey", "Australia"],
    "E": ["Ecuador", "Germany", "Ivory Coast", "Curaçao"],
    "F": ["Netherlands", "Sweden", "Japan", "Tunisia"],
    "G": ["Belgium", "Iran", "Egypt", "New Zealand"],
    "H": ["Spain", "Uruguay", "Saudi Arabia", "Cape Verde"],
    "I": ["Norway", "France", "Senegal", "Iraq"],
    "J": ["Argentina", "Austria", "Algeria", "Jordan"],
    "K": ["Colombia", "Portugal", "Uzbekistan", "DR Congo"],
    "L": ["England", "Croatia", "Panama", "Ghana"],
}

# Alle qualifizierten Teams (für Schnellzugriff)
ALL_TEAMS = [team for teams in WM2026_GROUPS.values() for team in teams]
