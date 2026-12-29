"""Step 3: save to and read from Hopsworks: the Feature Store (tables) and the Model Registry (models)."""
import json
import tempfile
from pathlib import Path

import pandas as pd

from config import secret

# table name: (version, primary key, description). A new column needs a new version.
TABLES = {
    "raw_observations": (2, ["unix_time", "source"], "Untouched hourly readings from each API"),
    "weather_features": (1, ["unix_time"], "Combined and cleaned hourly data with the extra feature columns"),
    "weather_targets": (1, ["unix_time"], "The real values 24 hours after each feature row"),
    "model_scores": (1, ["unix_time", "metric", "family", "part"], "Scores of every model in every training run"),
    "forecast_ledger": (1, ["unix_time", "metric", "model"], "Every forecast, and the agents' shared state after each run"),
    "alerts": (1, ["unix_time", "hazard"], "Alerts for the public, sensitive groups and outdoor workers"),
    "weather_reports": (1, ["unix_time"], "News-style weather reports"),
    "agent_decisions": (1, ["unix_time", "agent"], "What each agent decided in each run"),
    "agent_calls": (1, ["unix_time", "call"], "Prompt, response, latency and status of every LLM call, failed ones included"),
    "drift_log": (1, ["unix_time", "metric", "drift_type"], "Drift events: score, threshold and action taken"),
    "analysis": (1, ["unix_time", "name"], "EDA results, SHAP explanations and drift reference, as JSON text"),
}


class FeatureStore:
    def __init__(self):
        import hopsworks
        self.project = hopsworks.login(host=secret("HOPSWORKS_HOST"), port=443, project=secret("HOPSWORKS_PROJECT"),
                                       api_key_value=secret("HOPSWORKS_API_KEY"))
        self.fs = self.project.get_feature_store()

    def save(self, name, table):
        """Add new rows. A row with the same primary key is replaced, so there are never duplicates."""
        version, key, description = TABLES[name]
        table = table.copy()
        table["time_utc"] = pd.to_datetime(table["time_utc"], utc=True)
        table.insert(0, "unix_time", (table["time_utc"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1))
        group = self.fs.get_or_create_feature_group(
            name=name, version=version, description=description, primary_key=key, event_time="time_utc",
            online_enabled=False, time_travel_format="DELTA", statistics_config=False)
        group.insert(table, wait=True)
        print(f"  saved {len(table)} rows to {name}")

    def read(self, name, since=None):
        """Read a table, oldest row first. A table that was never written to comes back empty."""
        group = self.fs.get_feature_group(name, version=TABLES[name][0])
        if group is None:
            return pd.DataFrame()
        query = group.select_all()
        if since is not None:
            query = query.filter(group.unix_time >= int(pd.Timestamp(since).timestamp()))
        table = query.read()
        table["time_utc"] = pd.to_datetime(table["time_utc"], utc=True)
        return table.drop(columns="unix_time").sort_values("time_utc", ignore_index=True)

    def save_analysis(self, results):
        """Save {name: result} as JSON text."""
        now = pd.Timestamp.now("UTC").floor("s")
        self.save("analysis", pd.DataFrame([{"time_utc": now, "name": name, "content": json.dumps(result)}
                                            for name, result in results.items()]))

    def read_analysis(self):
        """The newest result for each name."""
        table = self.read("analysis")
        if table.empty:
            return {}
        table = table.drop_duplicates("name", keep="last")
        return {row["name"]: json.loads(row["content"]) for _, row in table.iterrows()}


class ModelStore:
    """The Model Registry. A model is only saved when it beats the current one, so the newest version is the champion."""

    def __init__(self, project):
        self.registry = project.get_model_registry()

    def _newest(self, metric):
        models = self.registry.get_models(f"agentweather_{metric}")
        return max(models, key=lambda m: m.version) if models else None

    def load(self, metric):
        """The champion and the facts saved with it, or (None, None) before the first training."""
        import joblib
        entry = self._newest(metric)
        if entry is None:
            return None, None
        folder = Path(entry.download())
        info = json.loads(next(folder.rglob("info.json")).read_text())
        return joblib.load(next(folder.rglob("model.joblib"))), {**info, "version": entry.version}

    def save(self, metric, model, info, scores):
        import joblib
        with tempfile.TemporaryDirectory() as folder:
            joblib.dump(model, Path(folder) / "model.joblib", compress=3)
            (Path(folder) / "info.json").write_text(json.dumps(info))
            entry = self.registry.python.create_model(
                name=f"agentweather_{metric}", metrics={k: v for k, v in scores.items() if v == v},  # no empty scores
                description=f"{info['family']}, trained on data up to {info['trained_until']}")
            entry.save(folder)
        return entry.version
