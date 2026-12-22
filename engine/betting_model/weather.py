"""Outdoor kickoff weather for football totals (Open-Meteo, free, no API key). Added 2026-12-22.

Reusable by sport through a venue registry (REGISTRY): NFL and NCAAF are registered now; MLB ballparks plug in on
2027-03-01 with register_venues("mlb", {...}, cf_azimuth={park: degrees from home plate to center field}) and
wind_components() turns the wind direction into "blowing out / blowing in" relative to center field.

Hourly forecast: https://api.open-meteo.com/v1/forecast with temperature_2m, wind_speed_10m, wind_gusts_10m,
wind_direction_10m, precipitation, snowfall, weather_code (F, mph, inch, UTC). Disk cache under data_cache/openmeteo_wx
(3 h TTL, outside git), 8 s timeout, one retry. Any failure, unknown venue without a city fallback, or a kickoff more
than 15 days out returns None: no adjustment, never an exception.

Totals adjustment (trial "outdoor_weather_totals", outdoor games only; indoor / closed roof = 0):
  wind    effective wind = max(sustained, 0.6 x gusts)
          <= 12 mph: 0; 12-15: linear 0 -> -1.5; 15-25: linear -1.5 -> -4.5; >= 25: -4.5 (wind cap)
  precip  rain in the kickoff hour: < 0.05 in: 0; 0.05-0.10: linear 0 -> -1.0; 0.10-0.30: linear -1.0 -> -2.5; cap -2.5
          snow in the kickoff hour (or a snow weather code): -1.0, plus -1.5 per inch of snowfall, cap -2.5
  cold    kickoff temperature < 20 F: -0.5, plus -0.025 per degree below 20, cap -1.0
  total   wind + precip + cold, floored at -6.0
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import math
import re
import time
import unicodedata
from pathlib import Path

from .config import CACHE

FORECAST = ("https://api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lon:.4f}"
            "&hourly=temperature_2m,wind_speed_10m,wind_gusts_10m,wind_direction_10m,precipitation,snowfall,weather_code"
            "&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=UTC&forecast_days=16")
CACHE_DIR = CACHE / "openmeteo_wx"
STATUS_FILE = CACHE / "open_meteo_outdoor_status.json"
TTL_S = 3 * 3600
TIMEOUT_S = 8
MAX_FORECAST_DAYS = 15
TRIAL_KEY = "outdoor_weather_totals"
TOTAL_CAP = -6.0

# --------------------------------------------------------------------------------------------- venue tables
# name -> (lat, lon, indoor). Coordinates are the stadium, or the venue city center from the cached Open-Meteo
# geocoding results (checked 2026-12-22 against each venue's state; Yankee Stadium and Stade de France corrected).
VENUES: dict[str, tuple[float, float, bool]] = {
    "AT&T Stadium": (32.7357, -97.1081, True),
    "Acrisure Bounce House": (28.5383, -81.3792, False),
    "Acrisure Stadium": (40.4406, -79.9959, False),
    "Aggie Memorial Stadium": (32.3123, -106.7783, False),
    "Alamodome": (29.4241, -98.4936, True),
    "Albertsons Stadium": (43.6135, -116.2035, False),
    "Alerus Center": (47.9253, -97.0328, True),
    "Allegacy Federal Credit Union Stadium": (36.0999, -80.2442, False),
    "Allegiant Stadium": (36.175, -115.1372, True),
    "Allen E. Paulson Stadium": (32.4488, -81.7832, False),
    "Allianz Arena": (48.1374, 11.5755, False),
    "Alumni Stadium (Chestnut Hill, MA)": (42.3306, -71.1662, False),
    "AmFirst Stadium": (33.8138, -85.7613, False),
    "Amon G. Carter Stadium": (32.7254, -97.3208, False),
    "Arrowhead Stadium": (39.0997, -94.5786, False),
    "Autzen Stadium": (44.0521, -123.0867, False),
    "Aviva Stadium": (53.3331, -6.2489, False),
    "Bank of America Stadium": (35.2271, -80.8431, False),
    "Beaver Stadium": (40.802, -77.8564, False),
    "Ben Hill Griffin Stadium": (29.6516, -82.3248, False),
    "Bill Snyder Family Stadium": (39.1836, -96.5717, False),
    "Bobby Dodd Stadium": (33.749, -84.388, False),
    "Bobcat Stadium (MT)": (45.6797, -111.0386, False),
    "Boone Pickens Stadium": (36.1156, -97.0584, False),
    "Bridgeforth Stadium": (38.4496, -78.8689, False),
    "Broadview Stadium": (42.8865, -78.8784, False),
    "Brooks Stadium (SC)": (33.836, -79.0478, False),
    "Bryant-Denny Stadium": (33.2098, -87.5692, False),
    "CEFCU Stadium": (37.3394, -121.895, False),
    "Caesars Superdome": (29.9547, -90.0751, True),
    "California Memorial Stadium": (37.8716, -122.2728, False),
    "Camp Randall Stadium": (43.0731, -89.4012, False),
    "Camping World Stadium": (28.5383, -81.3792, False),
    "Canvas Stadium": (40.5853, -105.0844, False),
    "Carter-Finley Stadium": (35.7721, -78.6386, False),
    "Casino Del Sol Stadium": (32.2217, -110.9265, False),
    "Centennial Bank Stadium": (35.8423, -90.7043, False),
    "Center Parc Stadium": (33.749, -84.388, False),
    "Chase Field": (33.4484, -112.074, True),
    "Clarence T.C. Ching Athletics Complex": (21.3069, -157.8583, False),
    "Corinthians Arena": (-23.5453, -46.4743, False),
    "Cotton Bowl": (32.7831, -96.8067, False),
    "Cramton Bowl": (32.3668, -86.3, False),
    "Croke Park": (53.3331, -6.2489, False),
    "DATCU Stadium": (33.2148, -97.1331, False),
    "DKR-Texas Memorial Stadium": (30.2672, -97.7431, False),
    "Dana J. Dykhouse Stadium": (44.3114, -96.7984, False),
    "David Booth Kansas Memorial Stadium": (38.9717, -95.2352, False),
    "Davis Wade Stadium": (33.4505, -88.8196, False),
    "Delaware Stadium": (39.6837, -75.7497, False),
    "Doak Campbell Stadium": (30.4383, -84.2807, False),
    "Donald W. Reynolds Razorback Stadium": (36.0626, -94.1574, False),
    "Dowdy-Ficklen Stadium": (35.6127, -77.3663, False),
    "Doyt L. Perry Stadium": (41.3748, -83.6513, False),
    "Elliott T. Bowers Stadium": (30.7235, -95.5508, False),
    "Empower Field at Mile High": (39.7392, -104.9847, False),
    "Estadio Banorte": (19.4285, -99.1277, False),
    "EverBank Stadium": (30.3322, -81.6556, False),
    "FC Bayern Munich Stadium": (48.1374, 11.5755, False),
    "Falcon Stadium": (38.9969, -104.8436, False),
    "Fargodome": (46.8772, -96.7898, True),
    "Fenway Park": (42.3584, -71.0598, False),
    "First Community Stadium": (29.7633, -95.3633, False),
    "FirstBank Stadium": (36.1659, -86.7844, False),
    "Flagler Credit Union Stadium": (26.3587, -80.0831, False),
    "Folsom Field": (40.015, -105.2706, False),
    "Ford Center At The Star": (33.1507, -96.8236, True),
    "Ford Field": (42.3314, -83.0457, True),
    "Galaxy Stadium": (33.5779, -101.8552, False),
    "Gerald J. Ford Stadium": (32.7831, -96.8067, False),
    "Gies Memorial Stadium": (40.1164, -88.2434, False),
    "Gillette Stadium": (42.0654, -71.2478, False),
    "Glass Bowl": (41.6639, -83.5552, False),
    "H. A. Chapman Stadium": (36.154, -95.9928, False),
    "Hancock Stadium": (40.5142, -88.9906, False),
    "Hancock Whitney Stadium": (30.6944, -88.043, False),
    "Hard Rock Stadium": (25.942, -80.2456, False),
    "Hardy M. Graham Stadium": (36.3434, -88.8503, False),
    "Highmark Stadium": (42.7676, -78.7439, False),
    "Highmark Stadium (Old)": (42.7676, -78.7439, False),
    "Hillsboro Stadium": (45.5228, -122.9898, False),
    "Hiram Bithorn Stadium": (18.4663, -66.1057, False),
    "Hornet Stadium": (38.5816, -121.4944, False),
    "Houchens Industries-L.T. Smith Stadium": (36.9903, -86.4436, False),
    "Huntington Bank Field": (41.4995, -81.6954, False),
    "Huntington Bank Stadium": (44.98, -93.2638, False),
    "Huskie Stadium": (41.9295, -88.7504, False),
    "Husky Stadium": (47.6062, -122.3321, False),
    "ICCU Dome": (42.8713, -112.4455, True),
    "Independence Stadium": (32.5251, -93.7502, False),
    "InfoCision Stadium": (41.0814, -81.519, False),
    "J. Lawrence Walkup Skydome": (35.1981, -111.6513, True),
    "JMA Wireless Dome": (43.0481, -76.1474, True),
    "Jack Trice Stadium": (42.0347, -93.6199, False),
    "Jerry Richardson Stadium": (35.2271, -80.8431, False),
    "Joan C. Edwards Stadium": (38.4192, -82.4451, False),
    "Joe Aillet Stadium": (32.5232, -92.6379, False),
    "Johnny \"Red\" Floyd Stadium": (35.8456, -86.3903, False),
    "Johnson Hagood Stadium": (32.7763, -79.9327, False),
    "Jordan-Hare Stadium": (32.6099, -85.4808, False),
    "Juan Ram\u00f3n Loubriel Stadium": (18.1777, -66.1132, False),
    "Kelly/Shorts Stadium": (43.5978, -84.7675, False),
    "Kenan Stadium": (35.9132, -79.0558, False),
    "Kessler Stadium": (40.2904, -74.0176, False),
    "Kidd Brewer Stadium": (36.2168, -81.6745, False),
    "Kinnick Stadium": (41.6611, -91.5302, False),
    "Kroger Field": (37.9887, -84.4777, False),
    "Kyle Field": (30.628, -96.3344, False),
    "L&N Federal Credit Union Stadium": (38.2542, -85.7594, False),
    "LaVell Edwards Stadium": (40.2338, -111.6585, False),
    "Lambeau Field": (44.5192, -88.0198, False),
    "Lane Stadium": (37.2296, -80.4139, False),
    "Levi's Stadium": (37.3541, -121.9552, False),
    "Lincoln Financial Field": (39.9524, -75.1636, False),
    "Los Angeles Memorial Coliseum": (34.0522, -118.2437, False),
    "Lucas Oil Stadium": (39.7684, -86.158, True),
    "Lumen Field": (47.6062, -122.3321, False),
    "M&T Bank Stadium": (39.2904, -76.6122, False),
    "M. M. Roberts Stadium": (31.3271, -89.2903, False),
    "Mackay Stadium": (39.5296, -119.8138, False),
    "Malone Stadium": (32.5093, -92.1193, False),
    "Maracan\u00e3 Stadium": (-22.9064, -43.1822, False),
    "Martin Stadium": (46.7313, -117.1796, False),
    "Maverik Stadium": (41.7355, -111.8344, False),
    "McLane Stadium": (31.5493, -97.1467, False),
    "Melbourne Cricket Ground": (-37.814, 144.9633, False),
    "Memorial Stadium": (38.9517, -92.3341, False),
    "Memorial Stadium (Bloomington, IN)": (39.1653, -86.5264, False),
    "Memorial Stadium (Clemson, SC)": (34.6834, -82.8374, False),
    "Memorial Stadium (Commerce, TX)": (33.2471, -95.9, False),
    "Memorial Stadium (Lincoln, NE)": (40.8, -96.667, False),
    "Memorial Stadium (Norman, OK)": (35.2226, -97.4395, False),
    "Memorial Stadium (Terre Haute, IN)": (39.4667, -87.4139, False),
    "Mercedes-Benz Stadium": (33.749, -84.388, True),
    "MetLife Stadium": (40.834, -74.0971, False),
    "Michie Stadium": (41.3915, -73.956, False),
    "Michigan Stadium": (42.2776, -83.7409, False),
    "Milan Puskar Stadium": (39.6295, -79.9559, False),
    "Mountain America Stadium": (33.4148, -111.9093, False),
    "Mustang Memorial Field at Spanos Stadium": (35.2828, -120.6596, False),
    "Navy-Marine Corps Memorial Stadium": (38.9786, -76.4918, False),
    "Neyland Stadium": (35.9606, -83.9207, False),
    "Nippert Stadium": (39.1271, -84.5144, False),
    "Nissan Stadium": (36.1659, -86.7844, False),
    "Northwest Stadium": (38.934, -76.8966, False),
    "Northwestern Medicine Field at Martin Stadium": (42.0411, -87.6901, False),
    "Notre Dame Stadium": (41.7002, -86.2379, False),
    "Ohio Stadium": (39.9612, -82.9988, False),
    "Olympic Stadium Berlin": (52.5244, 13.4105, False),
    "Our Lady of Lourdes Stadium": (30.2241, -92.0198, False),
    "Paycor Stadium": (39.1271, -84.5144, False),
    "Peden Stadium": (39.3292, -82.1013, False),
    "Pitbull Stadium": (25.7743, -80.1937, False),
    "Pratt & Whitney Stadium": (41.7823, -72.612, False),
    "Protective Stadium": (33.5207, -86.8025, False),
    "Raymond James Stadium": (27.9475, -82.4584, False),
    "Reliant Stadium": (29.7633, -95.3633, True),
    "Reser Stadium": (44.5646, -123.262, False),
    "Rice-Eccles Stadium": (40.7608, -111.8911, False),
    "Robert W. Plaster Stadium": (37.2153, -93.2982, False),
    "Robins Stadium": (37.5538, -77.4603, False),
    "Roos Field": (47.4874, -117.5758, False),
    "Rose Bowl": (34.1478, -118.1445, False),
    "Ross-Ade Stadium": (40.4259, -86.9081, False),
    "Roy Stewart Stadium": (36.6103, -88.3148, False),
    "Ryan Field": (42.0411, -87.6901, False),
    "Rynearson Stadium": (42.2411, -83.613, False),
    "S.B. Ballard Stadium": (36.8468, -76.2852, False),
    "SECU Stadium": (38.9807, -76.9369, False),
    "SHI Stadium": (40.4993, -74.399, False),
    "Saluki Stadium": (37.7273, -89.2168, False),
    "Sanford Stadium": (33.9609, -83.3779, False),
    "Santiago Bernab\u00e9u": (40.4165, -3.7026, True),
    "Scheumann Stadium": (40.1934, -85.3864, False),
    "Scott Stadium": (38.0293, -78.4767, False),
    "Shell Energy Stadium": (29.7633, -95.3633, False),
    "Simmons Bank Liberty Stadium": (35.1495, -90.049, False),
    "Snapdragon Stadium": (32.7157, -117.1647, False),
    "SoFi Stadium": (33.9617, -118.3531, False),
    "Soldier Field": (41.85, -87.65, False),
    "Spartan Stadium": (42.737, -84.4839, False),
    "Sporting Park": (39.1142, -94.6275, False),
    "Stade de France": (48.9245, 2.3602, False),
    "Stanford Stadium": (37.4241, -122.1661, False),
    "State Farm Stadium": (33.5386, -112.186, True),
    "Stewart Stadium": (41.223, -111.9738, False),
    "Sun Bowl": (31.7587, -106.4869, False),
    "TDECU Stadium": (29.7633, -95.3633, False),
    "TQL Stadium": (39.1271, -84.5144, False),
    "The DakotaDome": (42.7794, -96.9292, True),
    "Thomas A. Robinson National Stadium": (25.0582, -77.3431, False),
    "Tiger Stadium (LA)": (30.4433, -91.1875, False),
    "Tottenham Hotspur Stadium": (51.5085, -0.1257, False),
    "Toyota Stadium": (33.1507, -96.8236, False),
    "Truist Stadium": (36.0726, -79.792, False),
    "U.S. Bank Stadium": (44.98, -93.2638, True),
    "UC Davis Health Stadium": (38.5449, -121.7405, False),
    "UFCU Stadium": (29.8833, -97.9414, False),
    "UNI-Dome": (42.5278, -92.4455, True),
    "University Stadium (NM)": (35.0845, -106.6511, False),
    "Valley Children's Stadium": (36.7477, -119.7724, False),
    "Vaught-Hemingway Stadium": (34.3665, -89.5192, False),
    "Veterans Memorial Stadium (AL)": (31.8088, -85.9699, False),
    "Villanova Stadium": (39.9524, -75.1636, False),
    "Waldo Stadium": (42.2917, -85.5872, False),
    "Walens Family Field at Fifth Third Stadium": (34.0234, -84.6155, False),
    "Wallace Wade Stadium": (35.994, -78.8986, False),
    "War Memorial Stadium": (41.3114, -105.5911, False),
    "War Memorial Stadium (AR)": (34.7465, -92.2896, False),
    "Warren McGuirk Alumni Stadium": (42.3672, -72.5185, False),
    "Washington-Grizzly Stadium": (46.8721, -113.994, False),
    "Wembley Stadium": (51.5085, -0.1257, False),
    "William B. Greene Jr. Stadium": (36.3134, -82.3535, False),
    "Williams Stadium (VA)": (37.4138, -79.1423, False),
    "Williams-Brice Stadium": (34.0007, -81.0348, False),
    "Wrigley Field": (41.85, -87.65, False),
    "Yager Stadium": (39.507, -84.7452, False),
    "Yankee Stadium": (40.8296, -73.9262, False),
    "Yulman Stadium": (29.9547, -90.0751, False),
    "Zoeller Field at Dix Stadium": (41.1537, -81.3579, False),
}

# NFL: every home stadium by team abbreviation, plus neutral / international sites.
NFL_TEAMS: dict[str, str] = {
    "ARI": "State Farm Stadium", "ATL": "Mercedes-Benz Stadium", "BAL": "M&T Bank Stadium", "BUF": "Highmark Stadium",
    "CAR": "Bank of America Stadium", "CHI": "Soldier Field", "CIN": "Paycor Stadium", "CLE": "Huntington Bank Field",
    "DAL": "AT&T Stadium", "DEN": "Empower Field at Mile High", "DET": "Ford Field", "GB": "Lambeau Field",
    "HOU": "Reliant Stadium", "IND": "Lucas Oil Stadium", "JAX": "EverBank Stadium", "KC": "Arrowhead Stadium",
    "LV": "Allegiant Stadium", "LAC": "SoFi Stadium", "LAR": "SoFi Stadium", "MIA": "Hard Rock Stadium",
    "MIN": "U.S. Bank Stadium", "NE": "Gillette Stadium", "NO": "Caesars Superdome", "NYG": "MetLife Stadium",
    "NYJ": "MetLife Stadium", "PHI": "Lincoln Financial Field", "PIT": "Acrisure Stadium", "SF": "Levi's Stadium",
    "SEA": "Lumen Field", "TB": "Raymond James Stadium", "TEN": "Nissan Stadium", "WSH": "Northwest Stadium",
}
# Stadium-exact coordinates and roof type for NFL venues (override the city-level table).
NFL_VENUES: dict[str, tuple[float, float, bool]] = {
    "State Farm Stadium": (33.5276, -112.2626, True), "Mercedes-Benz Stadium": (33.7554, -84.4008, True),
    "M&T Bank Stadium": (39.2780, -76.6227, False), "Highmark Stadium": (42.7738, -78.7870, False),
    "Bank of America Stadium": (35.2258, -80.8528, False), "Soldier Field": (41.8623, -87.6167, False),
    "Paycor Stadium": (39.0955, -84.5161, False), "Huntington Bank Field": (41.5061, -81.6995, False),
    "AT&T Stadium": (32.7473, -97.0945, True), "Empower Field at Mile High": (39.7439, -105.0201, False),
    "Ford Field": (42.3400, -83.0456, True), "Lambeau Field": (44.5013, -88.0622, False),
    "Reliant Stadium": (29.6847, -95.4107, True), "NRG Stadium": (29.6847, -95.4107, True),
    "Lucas Oil Stadium": (39.7601, -86.1639, True), "EverBank Stadium": (30.3239, -81.6373, False),
    "Arrowhead Stadium": (39.0489, -94.4839, False), "Allegiant Stadium": (36.0909, -115.1833, True),
    "SoFi Stadium": (33.9535, -118.3392, False), "Hard Rock Stadium": (25.9580, -80.2389, False),
    "U.S. Bank Stadium": (44.9736, -93.2575, True), "Gillette Stadium": (42.0909, -71.2643, False),
    "Caesars Superdome": (29.9511, -90.0812, True), "MetLife Stadium": (40.8135, -74.0745, False),
    "Lincoln Financial Field": (39.9008, -75.1675, False), "Acrisure Stadium": (40.4468, -80.0158, False),
    "Levi's Stadium": (37.4030, -121.9700, False), "Lumen Field": (47.5952, -122.3316, False),
    "Raymond James Stadium": (27.9759, -82.5033, False), "Nissan Stadium": (36.1665, -86.7713, False),
    "Northwest Stadium": (38.9077, -76.8645, False),
    # neutral / international
    "Tottenham Hotspur Stadium": (51.6043, -0.0664, False), "Wembley Stadium": (51.5560, -0.2796, False),
    "Allianz Arena": (48.2188, 11.6247, False), "FC Bayern Munich Stadium": (48.2188, 11.6247, False),
    "Deutsche Bank Park": (50.0686, 8.6455, False), "Olympic Stadium Berlin": (52.5147, 13.2395, False),
    "Santiago Bernabéu": (40.4531, -3.6883, True), "Bernabeu": (40.4531, -3.6883, True),
    "Maracanã Stadium": (-22.9122, -43.2302, False), "Corinthians Arena": (-23.5453, -46.4743, False),
    "Melbourne Cricket Ground": (-37.8200, 144.9834, False), "Croke Park": (53.3607, -6.2511, False),
    "Aviva Stadium": (53.3352, -6.2285, False), "Stade de France": (48.9245, 2.3602, False),
    "Estadio Banorte": (19.3029, -99.1505, False), "Estadio Azteca": (19.3029, -99.1505, False),
}
# Domes / fixed or normally closed roofs, whatever ESPN's flag says.
ALWAYS_INDOOR = {"Caesars Superdome", "Mercedes-Benz Stadium", "AT&T Stadium", "State Farm Stadium", "Lucas Oil Stadium",
                 "Allegiant Stadium", "Ford Field", "U.S. Bank Stadium", "Reliant Stadium", "NRG Stadium", "Alamodome",
                 "JMA Wireless Dome", "Ford Center At The Star", "UNI-Dome", "The DakotaDome", "Fargodome",
                 "Alerus Center", "ICCU Dome", "J. Lawrence Walkup Skydome", "Santiago Bernabéu"}

REGISTRY: dict[str, dict] = {}


def register_venues(sport: str, venues: dict, cf_azimuth: dict | None = None) -> None:
    """Add or replace a sport's venue table: {venue name: (lat, lon, indoor)}. cf_azimuth (MLB, March 2027):
    {venue name: compass bearing in degrees from home plate to center field}."""
    REGISTRY[sport.lower()] = {"venues": dict(venues), "cf_azimuth": dict(cf_azimuth or {})}


register_venues("nfl", {**VENUES, **NFL_VENUES})
register_venues("ncaaf", VENUES)
register_venues("mlb", {})   # filled on 2027-03-01 with ballparks + cf_azimuth; same lookup and forecast code


def _norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


_NORM_CACHE: dict[str, dict] = {}


def _lookup_table(sport: str) -> dict:
    sp = (sport or "").lower()
    src = REGISTRY.get(sp, {}).get("venues")
    if sp not in _NORM_CACHE or _NORM_CACHE[sp].get("_src") is not src:
        ven = src or {}
        _NORM_CACHE[sp] = {_norm(k): v for k, v in ven.items()}
        _NORM_CACHE[sp]["_src"] = src
    return _NORM_CACHE[sp]


def _city_geo(city, state) -> dict | None:
    """Venue city/state -> coordinates from the existing cached Open-Meteo geocoding (football.geocode)."""
    if not isinstance(city, str) or not city.strip():
        return None
    if state is not None and not isinstance(state, str):
        state = None
    try:
        from .football import geocode
        return geocode(city, state)
    except Exception:
        return None


def resolve_venue(sport: str, venue: str | None = None, city: str | None = None, state: str | None = None,
                  indoor=None, home_abbr: str | None = None, neutral: bool = False) -> dict:
    """{name, lat, lon, indoor, source}. Never raises. source: venue table / NFL home team / city geocode / unknown."""
    sp = (sport or "").lower()
    table = _lookup_table(sp)
    hit, name, source = None, venue, None
    if venue and _norm(venue) in table:
        hit, source = table[_norm(venue)], "venue table"
    if hit is None and sp == "nfl" and home_abbr and not neutral:
        nm = NFL_TEAMS.get(str(home_abbr).upper().replace("WAS", "WSH"))
        if nm:
            hit, name, source = NFL_VENUES.get(nm), nm, "NFL home team"
    lat = lon = None
    ind = False
    if hit is not None:
        lat, lon, ind = hit
    else:
        g = _city_geo(city, state)
        if g:
            lat, lon, source = g["lat"], g["lon"], "city geocode"
        else:
            source = "unknown"
    indoor_flag = bool(ind) or (name in ALWAYS_INDOOR) or (venue in ALWAYS_INDOOR)
    if indoor is not None and not (isinstance(indoor, float) and math.isnan(indoor)):
        indoor_flag = indoor_flag or bool(indoor)
    return {"name": name or venue, "lat": lat, "lon": lon, "indoor": indoor_flag, "source": source}


# --------------------------------------------------------------------------------------------- forecast
_MEM: dict = {}


def _status_update(**kw) -> None:
    try:
        st = json.loads(STATUS_FILE.read_text()) if STATUS_FILE.exists() else {}
    except Exception:
        st = {}
    st.update(kw)
    try:
        STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATUS_FILE.write_text(json.dumps(st, indent=1))
    except OSError:
        pass


def status() -> dict:
    try:
        return json.loads(STATUS_FILE.read_text())
    except Exception:
        return {}


def _get(url: str, getter=None):
    if getter is not None:
        return getter(url)
    import requests
    last = None
    for _ in range(2):
        try:
            r = requests.get(url, timeout=TIMEOUT_S, headers={"User-Agent": "locksAI weather (Betting Edge)"})
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except Exception as e:
            last = type(e).__name__
    raise RuntimeError(last or "fetch failed")


def hourly_forecast(lat: float, lon: float, getter=None, cache_dir: Path | None = None, ttl_s: float = TTL_S) -> dict | None:
    """Open-Meteo hourly block for a point (cached ttl_s). None on failure (a stale cached copy is used if present)."""
    cdir = Path(cache_dir or CACHE_DIR)
    key = f"{lat:.3f}_{lon:.3f}"
    now = time.time()
    mem = _MEM.get((str(cdir), key))
    if mem and now - mem[0] < ttl_s and getter is None:
        return mem[1]
    p = cdir / f"{key}.json.gz"
    cached = None
    if p.exists():
        try:
            with gzip.open(p, "rt") as f:
                cached = json.load(f)
            if now - p.stat().st_mtime < ttl_s:
                _MEM[(str(cdir), key)] = (p.stat().st_mtime, cached)
                return cached
        except Exception:
            cached = None
    url = FORECAST.format(lat=lat, lon=lon)
    try:
        j = _get(url, getter)
        if not isinstance(j, dict) or "hourly" not in j:
            raise RuntimeError("no hourly block")
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            with gzip.open(p, "wt") as f:
                json.dump(j, f)
        except OSError:
            pass
        _MEM[(str(cdir), key)] = (now, j)
        if getter is None:
            s = status()
            _status_update(last_ok=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                           live_fetches=int(s.get("live_fetches", 0)) + 1, last_error=None)
        return j
    except Exception as e:
        if getter is None:
            s = status()
            _status_update(last_error=f"{type(e).__name__}: {e}"[:160],
                           last_error_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                           failures=int(s.get("failures", 0)) + 1)
        return cached


def _utc(ts) -> dt.datetime | None:
    try:
        import pandas as pd
        t = pd.Timestamp(ts)
        if pd.isna(t):
            return None
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        return t.to_pydatetime()
    except Exception:
        return None


def kickoff_weather(lat: float, lon: float, start_utc, getter=None, cache_dir: Path | None = None,
                    now: dt.datetime | None = None) -> dict | None:
    """Weather at the kickoff hour (UTC): temp_f, wind_mph, gust_mph, wind_dir_deg, precip_in, snow_cm, weather_code.
    None if unavailable or the kickoff is beyond the 16-day forecast."""
    t = _utc(start_utc)
    if t is None or lat is None or lon is None:
        return None
    now = now or dt.datetime.now(dt.timezone.utc)
    if (t - now).total_seconds() > MAX_FORECAST_DAYS * 86400 or (now - t).total_seconds() > 86400:
        return None
    j = hourly_forecast(float(lat), float(lon), getter=getter, cache_dir=cache_dir)
    h = (j or {}).get("hourly") or {}
    times = h.get("time") or []
    key = t.strftime("%Y-%m-%dT%H:00")
    if key not in times:
        key2 = (t + dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:00")
        if key2 in times:
            key = key2
        else:
            return None
    i = times.index(key)

    def val(name):
        arr = h.get(name) or []
        try:
            x = arr[i]
            return None if x is None else float(x)
        except (IndexError, TypeError, ValueError):
            return None
    return {"time_utc": key, "temp_f": val("temperature_2m"), "wind_mph": val("wind_speed_10m"),
            "gust_mph": val("wind_gusts_10m"), "wind_dir_deg": val("wind_direction_10m"),
            "precip_in": val("precipitation"), "snow_cm": val("snowfall"), "weather_code": val("weather_code")}


# --------------------------------------------------------------------------------------------- adjustment
def _lin(x, x0, x1, y0, y1):
    if x <= x0:
        return y0
    if x >= x1:
        return y1
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


SNOW_CODES = {71, 73, 75, 77, 85, 86}


def wind_adjustment(wind_mph, gust_mph=None) -> float:
    w = max(float(wind_mph or 0.0), 0.6 * float(gust_mph or 0.0))
    if w <= 12:
        return 0.0
    if w <= 15:
        return -_lin(w, 12, 15, 0.0, 1.5)
    return -_lin(w, 15, 25, 1.5, 4.5)


def precip_adjustment(precip_in, snow_cm=None, weather_code=None) -> float:
    snow_in = float(snow_cm or 0.0) / 2.54
    snowing = snow_in > 0 or (weather_code is not None and int(weather_code) in SNOW_CODES)
    if snowing:
        return -min(2.5, 1.0 + 1.5 * snow_in)
    p = float(precip_in or 0.0)
    if p < 0.05:
        return 0.0
    if p < 0.10:
        return -_lin(p, 0.05, 0.10, 0.0, 1.0)
    return -_lin(p, 0.10, 0.30, 1.0, 2.5)


def cold_adjustment(temp_f) -> float:
    if temp_f is None or float(temp_f) >= 20:
        return 0.0
    return -min(1.0, 0.5 + 0.025 * (20 - float(temp_f)))


def total_adjustment(wx: dict | None, indoor: bool = False) -> dict:
    """{adj, wind_adj, precip_adj, cold_adj}. Indoor or missing weather -> 0."""
    zero = {"adj": 0.0, "wind_adj": 0.0, "precip_adj": 0.0, "cold_adj": 0.0}
    if indoor or not wx:
        return zero
    w = wind_adjustment(wx.get("wind_mph"), wx.get("gust_mph"))
    p = precip_adjustment(wx.get("precip_in"), wx.get("snow_cm"), wx.get("weather_code"))
    c = cold_adjustment(wx.get("temp_f"))
    return {"adj": round(max(TOTAL_CAP, w + p + c), 2), "wind_adj": round(w, 2), "precip_adj": round(p, 2),
            "cold_adj": round(c, 2)}


def wind_components(wind_dir_deg, speed_mph, cf_azimuth_deg) -> dict | None:
    """MLB hook: wind_dir_deg is the direction the wind blows FROM (Open-Meteo). Returns out_mph (positive = blowing
    out toward center field) and cross_mph."""
    if None in (wind_dir_deg, speed_mph, cf_azimuth_deg):
        return None
    blow_to = (float(wind_dir_deg) + 180.0) % 360.0
    rel = math.radians(blow_to - float(cf_azimuth_deg))
    return {"out_mph": round(float(speed_mph) * math.cos(rel), 1), "cross_mph": round(float(speed_mph) * math.sin(rel), 1)}


def weather_note(info: dict) -> str:
    """Short human-readable note for feeds / pick reasons."""
    if info.get("indoor"):
        return "Weather: indoor (dome or closed roof), no weather adjustment"
    wx = info.get("wx")
    if not wx:
        why = info.get("why") or "no kickoff forecast"
        return f"Weather: outdoor, {why}, no weather adjustment"
    bits = []
    if wx.get("wind_mph") is not None:
        g = f" (gusts {wx['gust_mph']:.0f})" if wx.get("gust_mph") is not None else ""
        bits.append(f"{wx['wind_mph']:.0f} mph wind{g}")
    if wx.get("temp_f") is not None:
        bits.append(f"{wx['temp_f']:.0f}°F")
    if (wx.get("snow_cm") or 0) > 0:
        bits.append(f"snow {wx['snow_cm'] / 2.54:.1f} in")
    elif (wx.get("precip_in") or 0) >= 0.01:
        bits.append(f"rain {wx['precip_in']:.2f} in/h")
    adj = float(info.get("adj") or 0.0)
    tail = f"{adj:+.1f} pts total, trial" if abs(adj) >= 0.05 else "no total adjustment"
    if info.get("rolled_back"):
        tail = f"trial rolled back, would be {adj:+.1f} pts" if abs(adj) >= 0.05 else "trial rolled back"
    return f"Weather: {', '.join(bits)} (outdoor, {tail})"


# --------------------------------------------------------------------------------------------- games
def game_weather(sport: str, games, getter=None, cache_dir: Path | None = None, now: dt.datetime | None = None) -> dict:
    """{game_id: info} for a football games frame (venue, venue_city, venue_state, indoor, start_utc, home_abbr)."""
    out = {}
    counts = {"games": 0, "indoor": 0, "outdoor": 0, "outdoor_with_forecast": 0, "adjusted": 0}
    now_utc = now or dt.datetime.now(dt.timezone.utc)
    for r in games.itertuples(index=False):
        gid = getattr(r, "game_id", None)
        try:
            v = resolve_venue(sport, getattr(r, "venue", None), getattr(r, "venue_city", None),
                              getattr(r, "venue_state", None), getattr(r, "indoor", None),
                              getattr(r, "home_abbr", None), bool(getattr(r, "neutral", False)))
            info = {"venue": v["name"], "indoor": v["indoor"], "venue_source": v["source"], "wx": None, "adj": 0.0}
            counts["games"] += 1
            if v["indoor"]:
                counts["indoor"] += 1
            else:
                counts["outdoor"] += 1
                if v["lat"] is None:
                    info["why"] = "venue location unknown"
                else:
                    t = _utc(getattr(r, "start_utc", None))
                    wx = kickoff_weather(v["lat"], v["lon"], getattr(r, "start_utc", None), getter=getter,
                                         cache_dir=cache_dir, now=now)
                    info["wx"] = wx
                    if wx is None:
                        n = now or dt.datetime.now(dt.timezone.utc)
                        info["why"] = ("kickoff more than 15 days out" if t is not None and
                                       (t - n).total_seconds() > MAX_FORECAST_DAYS * 86400 else "forecast unavailable")
                    else:
                        counts["outdoor_with_forecast"] += 1
            a = total_adjustment(info["wx"], info["indoor"])
            info.update(a)
            if abs(a["adj"]) >= 0.05:
                counts["adjusted"] += 1
            info["note"] = weather_note(info)
            t_ = _utc(getattr(r, "start_utc", None))
            if t_ is not None and t_ < now_utc - dt.timedelta(hours=4):   # health counts: upcoming games only
                counts["games"] -= 1
                counts["indoor" if v["indoor"] else "outdoor"] -= 1
                if not v["indoor"] and info.get("wx"):
                    counts["outdoor_with_forecast"] -= 1
                if abs(a["adj"]) >= 0.05:
                    counts["adjusted"] -= 1
            out[gid] = info
        except Exception as e:  # never break a projection
            out[gid] = {"indoor": None, "wx": None, "adj": 0.0, "why": f"error {type(e).__name__}", "note": ""}
    if getter is None:
        s = status()
        runs = s.get("sports", {})
        runs[sport.lower()] = {**counts, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        _status_update(sports=runs)
    return out
