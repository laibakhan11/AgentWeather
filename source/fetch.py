"""Step 1: get raw data from the three APIs.

Every function returns a table with one row per hour, UTC time as the index,
and the same column names and units (°C, %, mm, km/h, µg/m³).
"""
import time

import pandas as pd
import requests

from config import CITY_BOX, LATITUDE, LONGITUDE, secret

# Open-Meteo name -> our name
WEATHER = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "precipitation": "precipitation",
    "surface_pressure": "pressure",
    "cloud_cover": "cloud_cover",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
}
POLLUTANTS = ["pm2_5", "pm10", "ozone", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide"]
COLUMNS = list(WEATHER.values()) + ["uv_index"] + POLLUTANTS


class SourceError(Exception):
    """An API did not give us usable data."""


def get_json(url, params):
    """Call an API, trying 3 times. Error messages never include the URL, because it contains the key."""
    for attempt in range(3):
        try:
            reply = requests.get(url, params=params, timeout=60)
            if reply.ok:
                return reply.json()
            problem = f"HTTP {reply.status_code}"
            if reply.status_code in (400, 401, 403, 404):
                break  # trying again will not help
        except (requests.RequestException, ValueError) as error:
            problem = type(error).__name__
        time.sleep(3 * (attempt + 1))
    raise SourceError(problem)


# ---------- Open-Meteo: main source ----------

def _open_meteo_hourly(url, variables, start, end):
    data = get_json(url, {
        "latitude": LATITUDE, "longitude": LONGITUDE, "hourly": ",".join(variables), "timezone": "UTC",
        "start_date": start.strftime("%Y-%m-%d"), "end_date": end.strftime("%Y-%m-%d"),
    })
    table = pd.DataFrame(data["hourly"])
    table["time"] = pd.to_datetime(table["time"], utc=True)
    return table.set_index("time").astype(float)


def open_meteo_weather(start, end):
    """Weather. Old dates and recent dates live on two addresses that use the same weather models."""
    recent = pd.Timestamp.now("UTC").normalize() - pd.Timedelta(days=30)
    parts = []
    if start < recent:
        parts.append(_open_meteo_hourly("https://historical-forecast-api.open-meteo.com/v1/forecast",
                                        WEATHER, start, min(end, recent - pd.Timedelta(days=1))))
    if end >= recent:
        parts.append(_open_meteo_hourly("https://api.open-meteo.com/v1/forecast", WEATHER, max(start, recent), end))
    return pd.concat(parts).rename(columns=WEATHER)


def open_meteo_air(start, end):
    """UV index and pollutants."""
    return _open_meteo_hourly("https://air-quality-api.open-meteo.com/v1/air-quality",
                              ["uv_index"] + POLLUTANTS, start, end)


# ---------- OpenWeather: backup ----------

def _openweather(path, **params):
    key = secret("OPENWEATHER_API_KEY")
    if not key:
        raise SourceError("key is missing")
    return get_json(f"https://api.openweathermap.org/data/2.5/{path}",
                    {"lat": LATITUDE, "lon": LONGITUDE, "appid": key, **params})


def openweather_air(start, end):
    """Pollutants, past and present."""
    names = {"pm2_5": "pm2_5", "pm10": "pm10", "o3": "ozone", "no2": "nitrogen_dioxide",
             "so2": "sulphur_dioxide", "co": "carbon_monoxide"}
    data = _openweather("air_pollution/history", start=int(start.timestamp()), end=int(end.timestamp()))
    table = pd.DataFrame([item["components"] for item in data["list"]], columns=list(names)).rename(columns=names)
    table.index = pd.to_datetime([item["dt"] for item in data["list"]], unit="s", utc=True).round("h")
    return table.astype(float).where(table >= 0)  # OpenWeather writes -9999 for a missing value


def openweather_now(start, end):
    """Current weather only: the free plan has no past weather."""
    now = _openweather("weather", units="metric")
    row = {
        "temperature": now["main"]["temp"],
        "humidity": now["main"]["humidity"],
        "pressure": now["main"].get("grnd_level"),
        "cloud_cover": now.get("clouds", {}).get("all"),
        "precipitation": now.get("rain", {}).get("1h", 0),
        "wind_speed": now["wind"]["speed"] * 3.6,  # m/s to km/h
        "wind_direction": now["wind"].get("deg"),
    }
    return pd.DataFrame([row], index=[pd.Timestamp(now["dt"], unit="s", tz="UTC").round("h")]).astype(float)


# ---------- AQICN: real stations, used only for comparison ----------

def aqicn(start, end):
    """AQI of the Lahore stations: the median for the whole city, and the highest for the worst area."""
    token = secret("AQICN_TOKEN")
    if not token:
        raise SourceError("token is missing")
    data = get_json("https://api.waqi.info/v2/map/bounds", {"latlng": CITY_BOX, "networks": "all", "token": token})
    if data["status"] != "ok":
        raise SourceError(str(data.get("data")))
    readings = pd.DataFrame({
        "aqi": pd.to_numeric([s["aqi"] for s in data["data"]], errors="coerce"),  # "-" means offline
        "time": pd.to_datetime([s["station"]["time"] for s in data["data"]], utc=True, format="ISO8601"),
    }).dropna()
    fresh = readings[readings["time"] > pd.Timestamp.now("UTC") - pd.Timedelta(hours=4)]
    if len(fresh) < 3:
        raise SourceError(f"only {len(fresh)} stations have a recent reading")
    hour = fresh["time"].dt.round("h").mode().iloc[0]  # the hour most stations report
    fresh = fresh[fresh["time"].dt.round("h") == hour]
    return pd.DataFrame({"station_aqi": [float(fresh["aqi"].median())],
                         "station_aqi_max": [float(fresh["aqi"].max())]}, index=[hour])


# Order matters: for a missing value we take the first source in this list that has it.
SOURCES = {
    "open_meteo_weather": open_meteo_weather,
    "open_meteo_air": open_meteo_air,
    "openweather_now": openweather_now,
    "openweather_air": openweather_air,
    "aqicn": aqicn,
}
HAS_HISTORY = ["open_meteo_weather", "open_meteo_air", "openweather_air"]


def fetch_all(start, end):
    """Call every source. One failing source is reported but does not stop the others."""
    tables, failed = [], {}
    for name, function in SOURCES.items():
        try:
            if name in HAS_HISTORY:  # ask for 90 days at a time
                parts, day = [], start
                while day <= end:
                    parts.append(function(day, min(day + pd.Timedelta(days=90, hours=-1), end)))
                    day += pd.Timedelta(days=90)
                table = pd.concat(parts)
            else:
                table = function(start, end)
        except SourceError as error:
            failed[name] = str(error)
        except Exception as error:  # the API changed its reply: report it and carry on
            failed[name] = f"unexpected reply ({type(error).__name__})"
        if name in failed:
            print(f"  {name}: FAILED, {failed[name]}")
            continue
        table = table[~table.index.duplicated(keep="last")]
        # Open-Meteo also returns the rest of today, which is a forecast. Keep the past only.
        table = table[(table.index >= start) & (table.index <= end)].dropna(how="all")
        print(f"  {name}: {len(table)} hours")
        tables.append(table.rename_axis("time_utc").reset_index().assign(source=name))
    if not tables:
        raise SystemExit("Every source failed, nothing was saved.")
    raw = pd.concat(tables, ignore_index=True)
    return raw.reindex(columns=["time_utc", "source"] + COLUMNS + ["station_aqi", "station_aqi_max"]), failed
