"""The four agents, connected in one LangGraph graph that runs every hour after the feature pipeline.

    forecast -> alert -> drift -> (once a day, or after a new alert) report

They share one state. It is saved in the forecast ledger after every run and loaded at the start of the next.
"""
import json
import os
import time
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import requests
from langgraph.graph import END, START, StateGraph

from config import HORIZON
from drift import LIVE_HOURS, check_data
from llm import Writer
from models import METRICS, Baseline, score, to_metric
from rules import alert_template, clock, find_hazards
from store import FeatureStore, ModelStore

HOUR = pd.Timedelta(hours=1)
LAHORE = "Asia/Karachi"
HISTORY_DAYS = 35          # SARIMAX and the drift check look back a few weeks
REPEAT_ALERT_HOURS = 24    # a hazard that stays active is written again once a day
REPORT_HOUR = 6            # the daily report is written by the first run after 6 am in Lahore
ERROR_HOURS = 72           # model drift: error of the last 3 days
MIN_FORECASTS = 24         # too few finished forecasts say nothing
RETRAIN_PAUSE_HOURS = 24   # drift can start one extra training run per day


class State(TypedDict, total=False):
    """Everything the agents share. `memory` is the part that is kept until the next run."""
    now: Any                 # this hour, UTC
    table: Any               # recent features
    ledger: Any              # recent forecasts
    forecast: Any            # next 24 hours, one row per hour (Lahore time), one column per metric
    champions: dict          # facts about the model that made each forecast
    new_forecasts: list
    hazards: list
    new_alerts: list
    drift_events: list
    report: dict
    decisions: list
    memory: dict


store = models = writer = None  # set in main()


def agent(name):
    """Wrap an agent: record its decision and time, and keep the other agents running if it fails."""
    def wrap(function):
        def run(state):
            started = time.time()
            try:
                update, decision = function(state)
                status = "ok"
            except Exception as error:
                update, decision, status = {}, f"{type(error).__name__}: {error}"[:400], "failed"
            print(f"{name}: {decision}", flush=True)
            record = {"agent": name, "decision": decision, "status": status, "seconds": round(time.time() - started, 1)}
            return {**update, "decisions": state["decisions"] + [record]}
        return run
    return wrap


# ---------- 1. Forecast ----------

@agent("Forecast")
def forecast_agent(state):
    """Predict the next 24 hours with the champion of each metric, and add the forecasts to the ledger."""
    now, table, ledger = state["now"], state["table"], state["ledger"]
    hours = table.index[-HORIZON:]  # the newest 24 rows: their answers are the next 24 hours
    hours = hours[hours + HORIZON * HOUR > now]
    if len(hours) == 0:
        raise RuntimeError(f"the newest data is from {table.index[-1]}, too old to forecast from")

    champions, new, columns, problems = {}, [], {}, []
    for metric in METRICS:
        try:
            model, info = models.load(metric)
            if model is None:
                raise RuntimeError("no trained model yet")
            values = to_metric(metric, model.predict(table, hours))
            if values.isna().any():
                raise RuntimeError("the model gave empty values")
            champions[metric] = {k: info[k] for k in ("family", "version", "validation_rmse", "drift_limit")}
            name = f"{info['family']} v{info['version']}"
        except Exception as error:  # fallback: the same value as 24 hours ago
            problems.append(f"{metric} ({str(error)[:80]})")
            values, name = to_metric(metric, Baseline().predict(table, hours)), "baseline"
        # A forecast that was already made for an hour is kept: rewriting it later would hide its real error
        made = ledger[(ledger["metric"] == metric) & (ledger["model"] == name)] if len(ledger) else ledger
        made = dict(zip(made["time_utc"], made["value"])) if len(made) else {}
        for hour, value in values.items():
            target = hour + HORIZON * HOUR
            if target not in made and pd.notna(value):
                made[target] = float(value)
                new.append({"time_utc": target, "metric": metric, "model": name, "value": float(value),
                            "issued_at": now.isoformat(), "state": ""})
        columns[metric] = pd.Series({hour + HORIZON * HOUR: made.get(hour + HORIZON * HOUR) for hour in hours}, dtype=float)
    forecast = pd.DataFrame(columns).tz_convert(LAHORE)
    decision = (f"Forecast {len(forecast)} hours for {len(METRICS)} metrics, {len(new)} new values. "
                + (f"Fell back to the baseline for {'; '.join(problems)}." if problems else "All champions were loaded."))
    return {"forecast": forecast, "champions": champions, "new_forecasts": new}, decision


# ---------- 2. Alert ----------

ALERT_TASK = ("Write a weather alert about the hazard in the facts. headline: at most 12 words. public, sensitive, outdoor_workers: "
              "one or two short sentences of practical advice for the general public, for sensitive groups (children, older "
              "adults, people with heart or lung conditions) and for outdoor workers.")


@agent("Alert")
def alert_agent(state):
    """Rules find the hazards. The LLM writes the text of new ones, or a template does if it fails."""
    if state.get("forecast") is None:
        raise RuntimeError("there is no forecast to check")
    now, active = state["now"], state["memory"].get("active_alerts", {})
    hazards = find_hazards(state["forecast"])
    still_active, new = {}, []
    for hazard in hazards:
        before = active.get(hazard["hazard"])
        is_new = (before is None or hazard["level"] > before["level"]
                  or now - pd.Timestamp(before["written_at"]) >= pd.Timedelta(hours=REPEAT_ALERT_HOURS))
        if is_new:
            facts = {k: hazard[k] for k in ("name", "level_name", "peak", "unit", "starts", "ends")}
            text, model = writer.ask("Alert", ALERT_TASK, facts, ["headline", "public", "sensitive", "outdoor_workers"])
            alert = {**hazard, **(text or alert_template(hazard)), "written_by": model or "template", "written_at": now.isoformat()}
            new.append(alert)
            still_active[hazard["hazard"]] = alert
        else:
            still_active[hazard["hazard"]] = before
    names = ", ".join(f"{h['name']} ({h['level_name']})" for h in hazards) or "none"
    memory = {**state["memory"], "active_alerts": still_active}
    return ({"hazards": hazards, "new_alerts": new, "memory": memory},
            f"Hazards in the next 24 hours: {names}. {len(new)} new alert(s) written.")


# ---------- 3. Drift ----------

def start_training(reason):
    """Press the 'Run workflow' button of the training pipeline through GitHub's API, and open an issue for the team."""
    repo, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_TOKEN")
    if not (repo and token):
        return "could not start training: not running on GitHub"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    try:
        reply = requests.post(f"https://api.github.com/repos/{repo}/actions/workflows/training_pipeline.yml/dispatches",
                              headers=headers, json={"ref": "main", "inputs": {"reason": reason[:200]}}, timeout=30)
        issue = requests.post(f"https://api.github.com/repos/{repo}/issues", headers=headers, timeout=30,
                              json={"title": "Drift detected, retraining started" if reply.ok else "Drift detected, retraining failed to start",
                                    "body": reason})
    except requests.RequestException as error:
        return f"could not start training: {type(error).__name__}"
    team = "team alerted" if issue.ok else f"team alert failed (HTTP {issue.status_code})"
    return f"retraining started, {team}" if reply.ok else f"could not start training (HTTP {reply.status_code}), {team}"


def check_models(ledger, table, champions, now):
    """RMSE of the forecasts for the last 3 days, against the usual error from validation."""
    result = {}
    if ledger.empty:
        return result
    past = ledger[(ledger["time_utc"] <= now) & (ledger["time_utc"] > now - ERROR_HOURS * HOUR)]
    for metric, info in champions.items():
        rows = past[past["metric"] == metric].sort_values("issued_at").drop_duplicates("time_utc", keep="last").set_index("time_utc")
        if len(rows) < MIN_FORECASTS:
            continue
        real = to_metric(metric, table.reindex(rows.index))
        if real.notna().sum() >= MIN_FORECASTS:
            result[metric] = {"score": round(score(metric, real, rows["value"])["rmse"], 3), "limit": round(info["drift_limit"], 3),
                              "usual": round(info["validation_rmse"], 3)}
    return result


@agent("Drift")
def drift_agent(state):
    """Compare live data with the training data, and recent errors with the usual errors."""
    now, table, memory = state["now"], state["table"], state["memory"]
    reference = store.read_analysis().get("drift_reference")
    scores = {"data": check_data(table.iloc[-LIVE_HOURS:], reference) if reference else {},
              "model": check_models(state["ledger"], table, state.get("champions", {}), now)}
    crossed = {f"{kind}:{metric}": (kind, metric, s) for kind, metrics in scores.items()
               for metric, s in metrics.items() if s["score"] > s["limit"]}

    action, last = "none", memory.get("last_retrain")
    if crossed:
        if last and now - pd.Timestamp(last) < RETRAIN_PAUSE_HOURS * HOUR:
            action = "logged, training already ran for drift in the last 24 hours"
        else:
            action = start_training("Drift: " + ", ".join(
                f"{metric} ({kind} drift, score {s['score']}, limit {s['limit']})" for kind, metric, s in crossed.values()))
            if action.startswith("retraining started"):
                last = now.isoformat()
    # Log a drift when it begins and when it leads to an action, not every hour that it continues
    known = memory.get("active_drift", [])
    events = [{"metric": metric, "drift_type": kind, "score": s["score"], "threshold": s["limit"], "action": action}
              for name, (kind, metric, s) in crossed.items() if name not in known or not action.startswith("logged")]
    if not reference:
        decision = "No training reference yet, so data drift could not be checked."
    else:
        decision = (f"Checked {len(scores['data'])} data columns and {len(scores['model'])} models. "
                    + (f"Drift in {', '.join(crossed)}: {action}." if crossed else "No drift."))
    memory = {**memory, "active_drift": list(crossed), "last_retrain": last, "drift_scores": scores}
    return {"drift_events": events, "memory": memory}, decision


# ---------- 4. Weather report ----------

REPORT_TASK = ("Write a news-style weather report for the next 24 hours. headline: at most 12 words. body: 110 to 170 words in 2 or 3 short "
               "paragraphs, starting with what matters most to people. Cover air quality, temperature, rain, humidity, UV and wind, "
               "and mention the alerts if there are any. These are forecasts, so do not present them as certain.")
COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]


def summarise(forecast, alerts):
    """The facts for the report."""
    def extreme(metric, digits=0):
        values = forecast[metric].dropna()
        return {"highest": round(float(values.max()), digits), "highest_at": clock(values.idxmax()),
                "lowest": round(float(values.min()), digits), "lowest_at": clock(values.idxmin())}
    angle = np.radians(forecast["wind_direction"])
    average = np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) % 360
    return {"period": f"{clock(forecast.index[0])} to {clock(forecast.index[-1])}", "city": "Lahore",
            "air_quality_index": extreme("aqi"), "temperature_c": extreme("temperature"), "humidity_percent": extreme("humidity"),
            "highest_uv_index": round(float(forecast["uv_index"].max()), 1),
            "highest_rain_chance_percent": round(float(forecast["rain_probability"].max() * 100)),
            "total_rain_mm": round(float(forecast["precipitation"].sum()), 1),
            "strongest_wind_kmh": round(float(forecast["wind_speed"].max())), "wind_mostly_from": COMPASS[int(round(average / 45)) % 8],
            "alerts": [f"{a['level_name']}: {a['name']}" for a in alerts]}


def report_template(f):
    """Report without an LLM."""
    air, warm, damp = f["air_quality_index"], f["temperature_c"], f["humidity_percent"]
    alerts = f"Active alerts: {'; '.join(f['alerts'])}. " if f["alerts"] else "There are no active alerts. "
    return {"headline": f"Lahore: AQI up to {air['highest']:g}, {warm['lowest']:g} to {warm['highest']:g} °C",
            "body": f"The air quality index in Lahore is expected to reach {air['highest']:g} around {air['highest_at']}, with the cleanest air "
                    f"around {air['lowest_at']} at {air['lowest']:g}. {alerts}\n\n"
                    f"Temperatures should range from {warm['lowest']:g} °C around {warm['lowest_at']} to {warm['highest']:g} °C around "
                    f"{warm['highest_at']}. The highest chance of rain in any hour is {f['highest_rain_chance_percent']}%, with about "
                    f"{f['total_rain_mm']:g} mm in total.\n\n"
                    f"Humidity will be between {damp['lowest']:g}% and {damp['highest']:g}%, and the UV index will peak at {f['highest_uv_index']:g}. "
                    f"Winds will come mostly from the {f['wind_mostly_from']}, up to {f['strongest_wind_kmh']:g} km/h."}


def report_is_due(state):
    """The road after the Drift Agent: write a report once a day and after every new alert."""
    if state.get("forecast") is None:
        return END
    local = state["now"].tz_convert(LAHORE)
    daily = local.hour >= REPORT_HOUR and state["memory"].get("last_daily_report") != f"{local:%Y-%m-%d}"
    first = "last_report" not in state["memory"]
    return "report" if daily or first or state.get("new_alerts") else END


@agent("Weather report")
def report_agent(state):
    """Turn the forecast and the alerts into one news-style report."""
    now, memory = state["now"], state["memory"]
    facts = summarise(state["forecast"], list(memory.get("active_alerts", {}).values()))
    text, model = writer.ask("Weather report", REPORT_TASK, facts, ["headline", "body"])
    reason = "new alert" if state.get("new_alerts") else "daily report"
    report = {**(text or report_template(facts)), "written_by": model or "template", "reason": reason}
    local = now.tz_convert(LAHORE)
    memory = {**memory, "last_report": now.isoformat()}
    if local.hour >= REPORT_HOUR:
        memory["last_daily_report"] = f"{local:%Y-%m-%d}"
    return {"report": report, "memory": memory}, f"Wrote a report ({reason}), text by {report['written_by']}."


# ---------- The graph ----------

def build_graph():
    graph = StateGraph(State)
    graph.add_node("forecast_agent", forecast_agent)
    graph.add_node("alert_agent", alert_agent)
    graph.add_node("drift_agent", drift_agent)
    graph.add_node("report", report_agent)
    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "drift_agent")
    graph.add_conditional_edges("drift_agent", report_is_due, ["report", END])
    graph.add_edge("report", END)
    return graph.compile()


def save_run(state, run_time):
    """Write everything that happened to the Feature Store."""
    def save(name, rows):
        if rows:
            store.save(name, pd.DataFrame(rows).assign(**({} if "time_utc" in rows[0] else {"time_utc": run_time})))
    memory = {"time_utc": run_time, "metric": "state", "model": "agents", "value": np.nan, "issued_at": run_time.isoformat(),
              "state": json.dumps(state["memory"])}
    save("forecast_ledger", state.get("new_forecasts", []) + [memory])
    columns = ["hazard", "name", "level", "level_name", "peak", "unit", "starts", "ends", "headline", "public", "sensitive",
               "outdoor_workers", "written_by"]
    save("alerts", [{c: a[c] for c in columns} | {"peak": float(a["peak"])} for a in state.get("new_alerts", [])])
    save("weather_reports", [state["report"]] if state.get("report") else [])
    save("drift_log", [{**e, "score": float(e["score"]), "threshold": float(e["threshold"])} for e in state.get("drift_events", [])])
    save("agent_calls", writer.log)
    save("agent_decisions", state["decisions"])


def main(now=None):
    global store, models, writer
    run_time = pd.Timestamp(now) if now else pd.Timestamp.now("UTC").floor("s")
    now = run_time.floor("h")
    store = FeatureStore()
    models = ModelStore(store.project)

    table = store.read("weather_features", since=now - pd.Timedelta(days=HISTORY_DAYS)).set_index("time_utc")
    table = table[~table.index.duplicated(keep="last")].asfreq("h")
    ledger = store.read("forecast_ledger", since=now - pd.Timedelta(days=5))
    calls = store.read("agent_calls", since=now - pd.Timedelta(days=1))
    writer = Writer(used_today=int((calls["status"] != "skipped").sum()) if len(calls) else 0)

    memory = {}
    if len(ledger):
        saved = ledger[ledger["metric"] == "state"]
        memory = json.loads(saved["state"].iloc[-1]) if len(saved) else {}
        ledger = ledger[ledger["metric"] != "state"]
    result = build_graph().invoke({"now": now, "table": table, "ledger": ledger, "memory": memory, "decisions": []})
    save_run(result, run_time)
    if any(d["status"] == "failed" for d in result["decisions"]):
        raise SystemExit("An agent failed. The reason is in the decisions above and in the agent_decisions table.")
    return result


if __name__ == "__main__":
    main()
