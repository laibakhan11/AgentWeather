"""Exploratory data analysis: what does Lahore's weather and air look like?

Saves charts to reports/figures and the numbers behind them to Hopsworks for the dashboard.
"""
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ROOT
from store import FeatureStore

logging.getLogger("matplotlib").setLevel(logging.WARNING)
FIGURES = ROOT / "reports" / "figures"
METRICS = {"aqi": "AQI", "temperature": "Temperature (°C)", "precipitation": "Rain (mm per hour)", "humidity": "Humidity (%)",
           "uv_index": "UV index", "wind_speed": "Wind speed (km/h)"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
AQI_BANDS = {"Good": 50, "Moderate": 100, "Unhealthy for sensitive groups": 150, "Unhealthy": 200, "Very unhealthy": 300,
             "Hazardous": 500}
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
# One hue from light to dark, because the bands are ordered from good to hazardous
BAND_COLORS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.constrained_layout.use": True, "savefig.dpi": 150})


def panels(title):
    figure, axes = plt.subplots(3, 2, figsize=(11, 9))
    figure.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    return figure, zip(axes.flat, METRICS.items())


def save(figure, name):
    figure.savefig(FIGURES / f"{name}.png")
    plt.close(figure)


def analyse(table):
    """All numbers in one dictionary. Table index is Lahore time."""
    month, hour = table.index.month, table.index.hour
    results = {"rows": len(table), "from": str(table.index[0]), "to": str(table.index[-1]),
               "filled_percent": float(100 * (table["filled_values"] > 0).mean())}

    results["summary"] = {
        m: {"mean": table[m].mean(), "median": table[m].median(), "std": table[m].std(), "min": table[m].min(),
            "p95": table[m].quantile(0.95), "max": table[m].max(), "missing_percent": 100 * table[m].isna().mean(),
            "same_as_yesterday": table[m].corr(table[m].shift(24))} for m in METRICS}
    results["by_month"] = {m: table[m].groupby(month).mean().reindex(range(1, 13)).tolist() for m in METRICS}
    results["by_hour"] = {m: table[m].groupby(hour).mean().tolist() for m in METRICS}
    winter = np.isin(month, [11, 12, 1, 2])
    results["by_hour_winter"] = {m: table[m][winter].groupby(hour[winter]).mean().tolist() for m in METRICS}
    results["by_hour_summer"] = {m: table[m][~winter].groupby(hour[~winter]).mean().tolist() for m in METRICS}
    results["autocorrelation"] = {m: [table[m].corr(table[m].shift(k)) for k in range(0, 73)] for m in METRICS}
    names = list(METRICS) + ["pressure", "cloud_cover", "pm2_5"]
    results["correlation"] = {"names": names, "values": table[names].corr().to_numpy().tolist()}

    band = pd.cut(table["aqi"], [-1, *AQI_BANDS.values()], labels=list(AQI_BANDS))
    share = pd.crosstab(month, band, normalize="index").mul(100).reindex(index=range(1, 13), columns=list(AQI_BANDS)).fillna(0)
    results["aqi_bands"] = {b: share[b].tolist() for b in AQI_BANDS}

    # Rain effect: average AQI from 24 hours before to 48 hours after rain starts, following a dry day
    day_rain = table["precipitation"].rolling(24).sum()
    starts = np.flatnonzero((table["precipitation"].rolling(6).sum().shift(-5) >= 5) & (day_rain.shift(1) < 0.1)
                            & (table["precipitation"] >= 0.1))
    windows = [table["aqi"].to_numpy()[s - 24:s + 49] for s in starts if s >= 24 and s + 49 <= len(table)]
    results["rain_effect"] = {"events": len(windows), "aqi": np.nanmean(windows, axis=0).tolist() if windows else []}

    # Wind rose: how often the wind comes from each direction, and the average AQI then
    compass = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    sector = pd.Series(np.round(table["wind_direction"] / 45) % 8, index=table.index)
    results["wind"] = {"directions": compass,
                       "share": sector.value_counts(normalize=True).mul(100).reindex(range(8)).fillna(0).tolist(),
                       "aqi": table["aqi"].groupby(sector).mean().reindex(range(8)).tolist()}
    return clean(results)


def clean(value):
    """Round numbers and turn NaN into None, so the result is valid JSON."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 3) if np.isfinite(value) else None
    return value


def findings(r):
    """The main results in plain sentences, written from the numbers."""
    def top(values, names):
        known = [(v, n) for v, n in zip(values, names) if v is not None]
        return max(known), min(known)
    hours = [f"{h}:00" for h in range(24)]
    (high, worst), (low, best) = top(r["by_month"]["aqi"], MONTHS)
    (night, late), (day, early) = top(r["by_hour"]["aqi"], hours)
    (hot, hottest), (cold, coldest) = top(r["by_month"]["temperature"], MONTHS)
    (wet, wettest), _ = top(r["by_month"]["precipitation"], MONTHS)
    unhealthy = np.mean(np.sum([r["aqi_bands"][b] for b in ("Unhealthy", "Very unhealthy", "Hazardous")], axis=0))
    lines = [f"AQI is worst in {worst} (average {high:.0f}) and best in {best} ({low:.0f}).",
             f"Over a day, AQI peaks around {late} ({night:.0f}) and is lowest around {early} ({day:.0f}).",
             f"Averaged over the months, AQI is unhealthy or worse {unhealthy:.0f}% of the time.",
             f"{hottest} is the hottest month (average {hot:.1f} °C) and {coldest} the coldest ({cold:.1f} °C).",
             f"{wettest} is the wettest month."]
    rain = r["rain_effect"]
    if rain["events"] >= 5:
        before, after = np.mean(rain["aqi"][:24]), np.mean(rain["aqi"][36:49])
        lines.append(f"Across {rain['events']} rain events, AQI went from {before:.0f} on the day before "
                     f"to {after:.0f} at 12 to 24 hours after the rain began.")
    links = {m: r["summary"][m]["same_as_yesterday"] or 0 for m in METRICS}
    easy, hard = max(links, key=links.get), min(links, key=links.get)
    lines.append(f"{METRICS[easy].split(' (')[0]} is the most similar to the same hour yesterday (correlation {links[easy]:.2f}); "
                 f"{METRICS[hard].split(' (')[0].lower()} is the least ({links[hard]:.2f}), so it is the hardest to forecast.")
    return lines


def draw(table, r):
    figure, axes = panels("Daily averages since the start of the data")
    daily = table[list(METRICS)].resample("D").mean()
    for ax, (m, label) in axes:
        ax.plot(daily.index, daily[m], color=BLUE, lw=0.5, alpha=0.45)
        ax.plot(daily.index, daily[m].rolling(30, center=True, min_periods=10).mean(), color=BLUE, lw=2)
        ax.set_title(label)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(figure, "1_daily")

    figure, axes = panels("Typical day: winter (Nov to Feb) and the rest of the year")
    for i, (ax, (m, label)) in enumerate(axes):
        ax.plot(r["by_hour_winter"][m], color=BLUE, lw=2, label="Nov to Feb")
        ax.plot(r["by_hour_summer"][m], color=ORANGE, lw=2, label="Mar to Oct")
        ax.set(title=label, xticks=range(0, 24, 3), xlabel="Hour in Lahore")
        if m != "temperature":
            ax.set_ylim(0, 1.1 * max(r["by_hour_winter"][m] + r["by_hour_summer"][m]))
        if i == 0:
            ax.legend(frameon=False)
    save(figure, "2_typical_day")

    figure, axes = panels("Spread of hourly values in each month")
    for ax, (m, label) in axes:
        if m == "precipitation":  # most hours are dry, so a spread shows nothing: show the monthly total instead
            total = [v * 24 * 30.4 for v in r["by_month"][m]]
            ax.bar(range(1, 13), total, color=BLUE, width=0.6)
            ax.set(title="Average rain in the month (mm)")
            ax.set_xticks(range(1, 13), MONTHS)
            ax.grid(axis="x", visible=False)
            continue
        ax.boxplot([table[m][table.index.month == k].dropna() for k in range(1, 13)], showfliers=False, widths=0.6,
                   patch_artist=True, boxprops={"facecolor": "#cce3fd", "edgecolor": BLUE}, medianprops={"color": INK, "lw": 1.5},
                   whiskerprops={"color": BLUE}, capprops={"color": BLUE})
        ax.set(title=label)
        ax.set_xticks(range(1, 13), MONTHS)
        ax.grid(axis="x", visible=False)
    save(figure, "3_months")

    figure, ax = plt.subplots(figsize=(10, 4.8))
    bottom = np.zeros(12)
    for (b, values), color in zip(r["aqi_bands"].items(), BAND_COLORS):
        ax.bar(MONTHS, values, bottom=bottom, color=color, width=0.75, edgecolor="white", linewidth=1.5, label=b)
        bottom += values
    ax.set(title="How often each AQI level occurs, by month", ylabel="% of hours", ylim=(0, 100))
    ax.grid(axis="x", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    save(figure, "4_aqi_levels")

    names, values = r["correlation"]["names"], np.array(r["correlation"]["values"], float)
    figure, ax = plt.subplots(figsize=(8, 6.6))
    colors = matplotlib.colors.LinearSegmentedColormap.from_list("", ["#ec4647", "#efefef", "#257de0"])
    image = ax.imshow(values, cmap=colors, vmin=-1, vmax=1)
    nice = [n.replace("_", " ") for n in names]
    ax.set_xticks(range(len(names)), nice, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), nice)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(values[i, j]) > 0.65 else INK)
    ax.set_title("Which measurements move together (1 = always, 0 = no link, -1 = opposite)")
    figure.colorbar(image, shrink=0.8)
    save(figure, "5_correlation")

    figure, axes = panels("How similar is a value to the one some hours earlier? (autocorrelation)")
    for ax, (m, label) in axes:
        ax.plot(r["autocorrelation"][m], color=BLUE, lw=2)
        ax.axvline(24, color=MUTED, lw=1, ls="--")
        ax.set(title=label.split(" (")[0], xticks=range(0, 73, 12), ylim=(min(0, *r["autocorrelation"][m]), 1.02), xlabel="Hours earlier")
    save(figure, "6_autocorrelation")

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    if r["rain_effect"]["aqi"]:
        left.plot(range(-24, 49), r["rain_effect"]["aqi"], color=BLUE, lw=2)
        left.axvline(0, color=MUTED, lw=1, ls="--")
    left.set(title=f"Average AQI around the start of rain ({r['rain_effect']['events']} events)", xlabel="Hours from the start of rain",
             xticks=range(-24, 49, 12))
    right.bar(r["wind"]["directions"], r["wind"]["aqi"], color=BLUE, width=0.6)
    right.set(title="Average AQI by the direction the wind comes from")
    right.grid(axis="x", visible=False)
    save(figure, "7_rain_and_wind")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    store = FeatureStore()
    table = store.read("weather_features").set_index("time_utc")
    table = table[~table.index.duplicated(keep="last")].asfreq("h").tz_convert("Asia/Karachi")
    results = analyse(table)
    results["findings"] = findings(results)
    draw(table, results)
    print("\n".join(results["findings"]))
    store.save_analysis({"eda": results})


if __name__ == "__main__":
    main()
