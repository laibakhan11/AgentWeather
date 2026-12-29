"""Hazard rules. Fixed limits decide whether there is a danger. The LLM never decides this, it only writes the text."""

LEVELS = {1: "Advisory", 2: "Warning", 3: "Severe"}

# hazard: (metric, name, unit, "above" or "below", limits for level 1, 2 and 3)
LIMITS = {
    "air_quality": ("aqi", "Unhealthy air", "AQI", "above", [151, 201, 301]),            # US EPA categories
    "heat": ("temperature", "Heat", "°C", "above", [38, 42, 45]),
    "cold": ("temperature", "Cold", "°C", "below", [4, 1, -2]),
    "heavy_rain": ("precipitation", "Heavy rain", "mm per hour", "above", [5, 15, 30]),
    "rain_likely": ("rain_probability", "Rain likely", "% chance", "above", [70]),
    "uv": ("uv_index", "Strong sun", "UV index", "above", [8, 11]),                      # WHO: very high, extreme
    "dry_air": ("humidity", "Very dry air", "% humidity", "below", [15]),
    "strong_wind": ("wind_speed", "Strong wind", "km/h", "above", [40, 60, 90]),
}
FOG = {"humidity": 93, "temperature": 15, "wind_speed": 7}   # very humid, cool and calm
HUMID_HEAT = {"humidity": 75, "temperature": 32}

# Used when the LLM is unavailable: (general public, sensitive groups, outdoor workers)
ADVICE = {
    "air_quality": ("Limit time outdoors, keep windows closed and wear a well-fitting mask outside.",
                    "Children, older adults and people with heart or lung conditions should stay indoors.",
                    "Wear a mask, take more breaks and move heavy work to the cleanest hours."),
    "heat": ("Drink water often and avoid the afternoon sun.",
             "Older adults, young children and pregnant women should stay in the coolest room available.",
             "Work in the early morning or evening, and rest in the shade every hour."),
    "cold": ("Dress in layers and never use a gas heater or coal in a closed room.",
             "Keep older adults and infants warm, especially overnight.",
             "Wear warm, dry clothes and gloves, and take breaks in a heated place."),
    "heavy_rain": ("Avoid flooded roads and underpasses, and stay away from electric poles.",
                   "People who need regular care should plan trips outside the rain hours.",
                   "Stop work at height and near electrical equipment while it rains."),
    "rain_likely": ("Carry an umbrella and allow extra travel time.",
                    "Take care on wet and slippery surfaces.",
                    "Cover materials and tools, and plan for wet conditions."),
    "uv": ("Use sunscreen, a hat and sunglasses around midday.",
           "Children and people with fair or sensitive skin should stay in the shade at midday.",
           "Cover your skin and take midday breaks in the shade."),
    "dry_air": ("Drink more water and protect dry skin and eyes.",
                "People with asthma or skin conditions may notice irritation.",
                "Drink water regularly and avoid dust where possible."),
    "strong_wind": ("Secure loose objects and keep away from billboards and old trees.",
                    "People with breathing problems should avoid blowing dust.",
                    "Stop work at height and secure scaffolding."),
    "fog": ("Drive slowly with fog lights and keep a safe distance. Check for road and flight delays.",
            "People with breathing problems should avoid going out in fog mixed with smog.",
            "Wear reflective clothing near roads."),
    "humid_heat": ("It will feel hotter than the thermometer shows. Drink water and stay cool.",
                   "Older adults and people with heart conditions should avoid effort in the hot hours.",
                   "Slow down, rest in the shade and drink water every 20 minutes."),
}


def clock(time):
    """3 pm Tuesday"""
    return f"{time.hour % 12 or 12} {'am' if time.hour < 12 else 'pm'} {time:%A}"


def find_hazards(forecast):
    """Check a forecast (one row per hour in Lahore time, one column per metric) against the rules."""
    found = []

    def add(hazard, name, level, hours, peak, unit):
        found.append({"hazard": hazard, "name": name, "level": level, "level_name": LEVELS[level], "peak": peak, "unit": unit,
                      "starts": clock(hours[0]), "ends": clock(hours[-1]), "hours": len(hours)})

    for hazard, (metric, name, unit, side, limits) in LIMITS.items():
        if metric not in forecast:
            continue
        values = forecast[metric].dropna() * (100 if metric == "rain_probability" else 1)
        sign = 1 if side == "above" else -1
        level = sum((sign * values >= sign * limit).any() for limit in limits)
        if level:
            peak = values.max() if side == "above" else values.min()
            add(hazard, name, int(level), values.index[sign * values >= sign * limits[0]], round(float(peak), 1), unit)

    if {"humidity", "temperature", "wind_speed"} <= set(forecast):
        fog = forecast[(forecast["humidity"] >= FOG["humidity"]) & (forecast["temperature"] <= FOG["temperature"])
                       & (forecast["wind_speed"] <= FOG["wind_speed"])]
        if len(fog):
            add("fog", "Fog possible", 1, fog.index, round(float(fog["humidity"].max()), 1), "% humidity")
        humid = forecast[(forecast["humidity"] >= HUMID_HEAT["humidity"]) & (forecast["temperature"] >= HUMID_HEAT["temperature"])]
        if len(humid):
            add("humid_heat", "Humid heat", 2, humid.index, round(float(humid["temperature"].max()), 1), "°C with high humidity")
    return found


def alert_template(hazard):
    """Alert text without an LLM."""
    public, sensitive, workers = ADVICE[hazard["hazard"]]
    peak, unit = f"{hazard['peak']:g}", hazard["unit"]
    amount = f"{unit} up to {peak}" if unit in ("AQI", "UV index") else f"reaching {peak}{'' if unit[0] in '%°' else ' '}{unit}"
    return {"headline": f"{hazard['level_name']}: {hazard['name'].lower()}, {amount}",
            "public": public, "sensitive": sensitive, "outdoor_workers": workers}
