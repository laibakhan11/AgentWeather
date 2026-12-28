
import os
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
LAT, LON = 31.5204, 74.3587  # Lahore


def key(name):
    value = (os.getenv(name) or "").strip()
    if not value:
        raise RuntimeError(f"{name} is empty or missing in .env")
    return value


def get(url, **kwargs):
    r = requests.get(url, timeout=30, **kwargs)
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}" + (" (key is wrong or not active yet)" if r.status_code == 401 else ""))
    return r.json()


def open_meteo():
    d = get("https://api.open-meteo.com/v1/forecast",
            params={"latitude": LAT, "longitude": LON, "current": "temperature_2m"})
    return f"Lahore is {d['current']['temperature_2m']} °C"


def openweather():
    d = get("https://api.openweathermap.org/data/2.5/weather",
            params={"lat": LAT, "lon": LON, "units": "metric", "appid": key("OPENWEATHER_API_KEY")})
    return f"Lahore is {d['main']['temp']} °C"


def aqicn():
    """The city feed can be years out of date, so list stations around Lahore with a reading from the last 6 hours."""
    d = get("https://api.waqi.info/v2/map/bounds",
            params={"latlng": "31.25,74.05,31.75,74.65", "networks": "all", "token": key("AQICN_TOKEN")})
    if d["status"] != "ok":
        raise RuntimeError(str(d.get("data")))
    now, fresh = datetime.now(timezone.utc), []
    for s in d["data"]:
        age = (now - datetime.fromisoformat(s["station"]["time"])).total_seconds() / 3600
        if s["aqi"].isdigit() and age <= 6:
            fresh.append(f"\n          @{s['uid']}  AQI {s['aqi']}, {age:.0f} h old, {s['station']['name']}")
    if not fresh:
        raise RuntimeError(f"the token works, but none of the {len(d['data'])} stations has a recent reading")
    return f"{len(fresh)} of {len(d['data'])} stations are live" + "".join(fresh[:15])


def groq():
    d = get("https://api.groq.com/openai/v1/models", headers={"Authorization": "Bearer " + key("GROQ_API_KEY")})
    names = [m["id"] for m in d["data"]]
    return "gpt-oss-120b available" if "openai/gpt-oss-120b" in names else f"connected, models: {names}"


def hopsworks():
    import hopsworks as hw
    project = hw.login(host=key("HOPSWORKS_HOST"), port=443, project=key("HOPSWORKS_PROJECT"),
                       api_key_value=key("HOPSWORKS_API_KEY"))
    store = project.get_feature_store().name
    project.get_model_registry()
    return f"feature store '{store}' and model registry connected"


for check in (open_meteo, openweather, aqicn, groq, hopsworks):
    try:
        print(f"OK      {check.__name__}: {check()}")
    except requests.RequestException as e:  # its text contains the URL, and so the key
        print(f"FAILED  {check.__name__}: network problem ({type(e).__name__})")
    except Exception as e:
        print(f"FAILED  {check.__name__}: {type(e).__name__}: {str(e)[:300]}")
