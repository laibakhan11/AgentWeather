"""Data drift check: does this week's weather still look like the training data?

PSI (Population Stability Index) compares two distributions: 0 means the same, above 0.25 is a clear change.
Winter is always different from the yearly average, so we compare with the SAME SEASON in earlier data.
"""
import numpy as np
import pandas as pd

WATCHED = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "pressure", "pm2_5"]
SEASON_DAYS = 30     # compare with 30 days before and after today's date in every training year
LIVE_HOURS = 24 * 7  # one week of live data
MIN_PSI = 0.25


def shares(values, edges):
    counts = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)[0]
    return np.maximum(counts / max(counts.sum(), 1), 0.001)  # never zero, because of the logarithm


def psi(live, normal):
    live, normal = np.asarray(live), np.asarray(normal)
    return float(((live - normal) * np.log(live / normal)).sum())


def build_reference(table, today):
    """Summarise the training data for this season. Saved after each training."""
    distance = np.abs(table.index.dayofyear - today.dayofyear)
    season = table[np.minimum(distance, 365 - distance) <= SEASON_DAYS]
    reference = {}
    for signal in WATCHED:
        values = season[signal].dropna()
        edges = np.unique(np.quantile(values, np.linspace(0, 1, 11)))
        if len(edges) < 3:  # almost always the same value, e.g. rain: use dry / light / heavier
            edges = np.array([0, 0.1, 1, max(values.max(), 2)]) if signal == "precipitation" else np.array(
                [values.min() - 1, values.median(), values.max() + 1])
        normal = shares(values, edges)
        # Even a normal week differs from the season. The limit is what 95% of past weeks stayed under.
        past = [psi(shares(week.dropna(), edges), normal)
                for start in range(0, len(values) - LIVE_HOURS, 24)
                if (week := values.iloc[start:start + LIVE_HOURS]).index[-1] - week.index[0] < pd.Timedelta(days=8)]
        limit = max(MIN_PSI, float(np.quantile(past, 0.95))) if past else MIN_PSI
        reference[signal] = {"edges": edges.tolist(), "normal": normal.tolist(), "limit": round(limit, 3)}
    return reference


def check_data(live, reference):
    """PSI and limit for every watched column."""
    return {signal: {"score": round(psi(shares(live[signal].dropna(), np.array(r["edges"])), r["normal"]), 3),
                     "limit": r["limit"]}
            for signal, r in reference.items() if live[signal].notna().sum() >= LIVE_HOURS // 2}
