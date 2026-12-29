"""Settings used by every other file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # on GitHub there is no .env, the keys come from Secrets

# City
LATITUDE, LONGITUDE = 31.5204, 74.3587             # Lahore
CITY_BOX = "31.25,74.05,31.75,74.57"               # area searched for AQICN stations, ends at the Wagha border

# Data collection
HISTORY_START = "2023-01-01"
SAVE_HOURS = 72       # every hourly run saves the last 3 days again, so missed runs repair themselves
WARMUP_HOURS = 240    # extra older hours needed to calculate lags and averages correctly
MAX_FORWARD_FILL = 3  # hours
HORIZON = 24          # we predict 24 hours ahead
RAIN_MM = 0.1         # an hour counts as rainy from this amount


def secret(name):
    """Read a key. Blank counts as missing."""
    return (os.getenv(name) or "").strip()
