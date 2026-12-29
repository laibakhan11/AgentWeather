"""Step 2: turn raw data into the table our models learn from.

raw data -> one row per hour -> fill gaps -> AQI -> extra columns -> 24 h later answers

Every step only looks at the past. If a row could see the future, the scores
would look great in testing and fail in real life (data leakage).
"""
import numpy as np
import pandas as pd

from config import HORIZON, MAX_FORWARD_FILL, RAIN_MM
from fetch import COLUMNS, POLLUTANTS, SOURCES

# What we predict. Wind direction is split into two parts (u, v), because
# 359° and 1° are almost the same direction but look far apart as numbers.
TARGETS = ["aqi", "temperature", "precipitation", "rain", "humidity", "uv_index", "wind_speed", "wind_u", "wind_v"]

SIGNALS = TARGETS + ["pressure", "cloud_cover", "pm2_5"]
CALENDAR = ["hour_sin", "hour_cos", "year_sin", "year_cos", "month_of_year", "is_weekend"]
EXTRAS = ["lag3", "lag24", "mean6", "mean24", "std24", "change1"]
# The columns a model is allowed to use
FEATURES = (SIGNALS + CALENDAR + [p for p in POLLUTANTS if p != "pm2_5"]
            + [f"{signal}_{extra}" for signal in SIGNALS for extra in EXTRAS])


def combine_sources(raw):
    """One row per hour. Open-Meteo first; the backup only fills values that Open-Meteo is missing."""
    hours = pd.date_range(raw["time_utc"].min(), raw["time_utc"].max(), freq="h", name="time_utc")
    table = pd.DataFrame(np.nan, index=hours, columns=COLUMNS)
    for source in SOURCES:
        rows = raw[raw["source"] == source].drop_duplicates("time_utc", keep="last").set_index("time_utc")
        table = table.fillna(rows[COLUMNS].reindex(hours))
    return table


def fill_gaps(table):
    """Gaps up to 3 hours: repeat the last value. Longer: same hour yesterday. Still empty: leave empty."""
    filled = table.ffill(limit=MAX_FORWARD_FILL)
    return filled.fillna(table.shift(24))


# US EPA table. unit = µg/m³ in one unit of the table, limits = the levels where AQI is 0, 50, 100, ...
AQI_LEVELS = [0, 50, 100, 150, 200, 300, 500]
AQI_TABLE = {
    #                    unit  average    limits
    "pm2_5":            (1,    "nowcast", [0, 9, 35.4, 55.4, 125.4, 225.4, 325.4]),
    "pm10":             (1,    "nowcast", [0, 54, 154, 254, 354, 424, 604]),
    "ozone":            (1.96, 8,         [0, 54, 70, 85, 105, 200, 604]),
    "nitrogen_dioxide": (1.88, 1,         [0, 53, 100, 360, 649, 1249, 2049]),
    "sulphur_dioxide":  (2.62, 1,         [0, 35, 75, 185, 304, 604, 1004]),
    "carbon_monoxide":  (1145, 8,         [0, 4.4, 9.4, 12.4, 15.4, 30.4, 50.4]),
}


def nowcast(values):
    """EPA's 12-hour average. When pollution changes fast, recent hours count more."""
    def one_window(window):
        window = window[::-1]  # newest first
        known = ~np.isnan(window)
        if known[:3].sum() < 2:
            return np.nan  # EPA rule: 2 of the last 3 hours are needed
        highest, lowest = window[known].max(), window[known].min()
        weight = max(lowest / highest, 0.5) if highest > 0 else 1
        weights = weight ** np.arange(len(window))
        return (window[known] * weights[known]).sum() / weights[known].sum()
    return values.rolling(12, min_periods=2).apply(one_window, raw=True)


def calculate_aqi(table):
    """Score each pollutant from 0 to 500. The worst score is the AQI."""
    scores = pd.DataFrame(index=table.index)
    for pollutant, (unit, average, limits) in AQI_TABLE.items():
        amount = table[pollutant] / unit
        amount = nowcast(amount) if average == "nowcast" else amount.rolling(average, min_periods=1).mean()
        scores[pollutant] = np.interp(amount, limits, AQI_LEVELS)
    # Without PM2.5, the main pollutant in Lahore, the AQI would come out far too low
    return scores.max(axis=1).where(scores["pm2_5"].notna()).round()


def add_features(table):
    """Add the extra columns that help a model see what is going on."""
    table = table.copy()
    table["aqi"] = calculate_aqi(table)
    table["rain"] = (table["precipitation"] >= RAIN_MM).astype(float).where(table["precipitation"].notna())
    angle = np.radians(table["wind_direction"])
    table["wind_u"] = -table["wind_speed"] * np.sin(angle)
    table["wind_v"] = -table["wind_speed"] * np.cos(angle)

    # Calendar. Sine and cosine turn the clock into a circle, so 23:00 sits next to 00:00.
    time = table.index
    table["hour_sin"], table["hour_cos"] = np.sin(2 * np.pi * time.hour / 24), np.cos(2 * np.pi * time.hour / 24)
    table["year_sin"] = np.sin(2 * np.pi * time.dayofyear / 365.25)
    table["year_cos"] = np.cos(2 * np.pi * time.dayofyear / 365.25)
    table["hour_of_day"], table["day_of_month"], table["month_of_year"] = time.hour, time.day, time.month
    table["is_weekend"] = (time.dayofweek >= 5).astype(int)

    extra = {}
    for signal in SIGNALS:
        values = table[signal]
        extra[f"{signal}_lag3"] = values.shift(3)                               # 3 hours ago
        extra[f"{signal}_lag24"] = values.shift(24)                             # same hour yesterday
        extra[f"{signal}_mean6"] = values.rolling(6, min_periods=4).mean()      # average of the last 6 hours
        extra[f"{signal}_mean24"] = values.rolling(24, min_periods=18).mean()   # average of the last day
        extra[f"{signal}_std24"] = values.rolling(24, min_periods=18).std()     # how much it moved in a day
        extra[f"{signal}_change1"] = values.diff()                              # change since last hour
    return pd.concat([table, pd.DataFrame(extra, index=table.index)], axis=1).round(4)


def make_targets(features, observed):
    """The answers: each row gets the real values from 24 hours later.

    The newest 24 rows have no answer yet, so they are left out here and used for forecasting.
    Values we filled in ourselves are not used as answers: a model must be judged on real data.
    """
    needs = {"aqi": ["pm2_5"], "rain": ["precipitation"],
             "wind_u": ["wind_speed", "wind_direction"], "wind_v": ["wind_speed", "wind_direction"]}
    answers = pd.DataFrame(index=features.index)
    for target in TARGETS:
        really_measured = observed[needs.get(target, [target])].notna().all(axis=1)
        answers[f"target_{target}"] = features[target].where(really_measured).shift(-HORIZON)
    return answers.iloc[:-HORIZON].dropna(how="all")


def build_tables(raw):
    """Raw data in, feature table and target table out."""
    observed = combine_sources(raw)
    filled = fill_gaps(observed)
    features = add_features(filled)
    features["filled_values"] = (observed.isna() & filled.notna()).sum(axis=1)
    return features, make_targets(features, observed)
