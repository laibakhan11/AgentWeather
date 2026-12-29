"""Feature pipeline: collect, clean, add features, save.

python source/pipeline.py --preview            last 7 days to preview.csv, nothing goes to Hopsworks
python source/pipeline.py                      the hourly run
python source/pipeline.py --start 2023-01-01   fill in history (backfill)

The hourly run and the backfill use exactly the same code. Saving needs Linux, so it runs on GitHub.
"""
import argparse

import pandas as pd

from config import HISTORY_START, HORIZON, ROOT, SAVE_HOURS, WARMUP_HOURS
from features import build_tables
from fetch import fetch_all


def run(start=None, preview=False):
    now = pd.Timestamp.now("UTC").floor("h")
    if start:
        save_from = pd.Timestamp(start, tz="UTC")
    else:
        save_from = now - pd.Timedelta(hours=168 if preview else SAVE_HOURS)
    # Start earlier than we save, so the first saved row already has its lags and averages
    fetch_from = (save_from - pd.Timedelta(hours=WARMUP_HOURS)).normalize()

    print(f"Collecting {fetch_from:%Y-%m-%d} to {now:%Y-%m-%d %H:%M} UTC")
    raw, failed = fetch_all(fetch_from, now)

    store = None
    if not preview:
        from store import FeatureStore
        store = FeatureStore()
        if "open_meteo_weather" in failed or "open_meteo_air" in failed:
            if start:
                raise SystemExit("Open-Meteo failed, so the history would be incomplete. Please run it again.")
            # The backup has no past weather, so take the earlier hours from what we already saved
            raw = pd.concat([store.read("raw_observations", since=fetch_from), raw], ignore_index=True)
            raw = raw.drop_duplicates(["time_utc", "source"], keep="last")

    features, targets = build_tables(raw)
    features = features[features.index >= save_from]
    # Rows from the 24 hours before get their answer now
    targets = targets[targets.index >= save_from - pd.Timedelta(hours=HORIZON)]
    print(f"Built {len(features)} feature rows and {len(targets)} target rows, "
          f"{int(features['filled_values'].sum())} missing values were filled")

    if preview:
        features.join(targets).tz_convert("Asia/Karachi").tz_localize(None).to_csv(
            ROOT / "preview.csv", index_label="lahore_time")
        print("Saved preview.csv")
        return
    store.save("raw_observations", raw[raw["time_utc"] >= save_from])
    store.save("weather_features", features.reset_index())
    store.save("weather_targets", targets.reset_index())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", help=f"first day of history to load, for example {HISTORY_START}")
    parser.add_argument("--preview", action="store_true", help="only write preview.csv")
    options = parser.parse_args()
    run(options.start, options.preview)
