"""AgentWeather dashboard. It only reads from Hopsworks: all the work happens in GitHub Actions.

Run locally: streamlit run dashboard/app.py
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "source"))
from config import LATITUDE, LONGITUDE  # noqa: E402

LAHORE = "Asia/Karachi"
BLUE, ORANGE, GREY, INK, SOFT, GRID = "#257de0", "#e0641f", "#9fb0be", "#17293a", "#4d6275", "#e3eaf0"
NAMES = {"aqi": "Air quality (AQI)", "temperature": "Temperature (°C)", "precipitation": "Rain amount (mm)",
         "rain_probability": "Chance of rain (0 to 1)", "humidity": "Humidity (%)", "uv_index": "UV index",
         "wind_speed": "Wind speed (km/h)", "wind_direction": "Wind direction (degrees)", "pm2_5": "PM2.5", "pressure": "Pressure (hPa)",
         "cloud_cover": "Cloud cover (%)", "rain": "Rain or no rain", "wind_u": "Wind, west to east", "wind_v": "Wind, south to north"}
FAMILIES = {"baseline": "Same as yesterday", "sarimax": "SARIMAX", "ridge": "Ridge", "random_forest": "Random Forest", "lstm": "LSTM"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

st.set_page_config(page_title="AgentWeather Lahore", page_icon=":material/partly_cloudy_day:", layout="wide")
st.html("""<style>
.stApp{background:#eaf1f6} .stApp header{display:none} .block-container{padding:0 0 3rem;max-width:100%}
[role=tablist]{background:#fff;padding:8px max(30px,calc(50vw - 640px)) 0;gap:28px;border-bottom:1px solid #d5e0e8;overflow-x:auto}
[role=tab]{padding-bottom:10px} [role=tab] p{font-size:16.5px;font-weight:500} [role=tab][aria-selected=true] p{font-weight:700}
.st-key-agents,.st-key-models,.st-key-data,.st-key-drift,.st-key-detail{max-width:1340px;margin:0 auto;padding:22px 30px 0}
.stPlotlyChart,[class*=st-key-card],[data-testid=stExpander] details,[data-testid=stMetric]{background:#fff;border-radius:14px;overflow:hidden}
h2{font-size:27px!important;letter-spacing:-.5px;padding-bottom:0!important} h3{font-size:19px!important;padding-bottom:0!important}
@media(max-width:700px){.st-key-agents,.st-key-models,.st-key-data,.st-key-drift,.st-key-detail{padding:16px 12px 0}}
</style>""")


# ---------- Data ----------

@st.cache_resource(show_spinner=False)
def feature_store():
    from store import FeatureStore
    return FeatureStore()


@st.cache_data(ttl=600, show_spinner=False)
def load():
    """Everything the pages need, refreshed every 10 minutes."""
    store, now = feature_store(), pd.Timestamp.now("UTC")

    def read(name, days):
        return store.read(name, since=now - pd.Timedelta(days=days))
    columns = ["aqi", "temperature", "precipitation", "rain", "humidity", "uv_index", "wind_speed", "wind_direction"]
    features = read("weather_features", 30).set_index("time_utc")[columns].rename(columns={"rain": "rain_probability"})
    raw = read("raw_observations", 3)
    station = raw[raw["source"] == "aqicn"][["time_utc", "station_aqi", "station_aqi_max"]].dropna() if len(raw) else raw
    ledger = read("forecast_ledger", 30)
    state = {}
    if len(ledger):
        saved = ledger[ledger["metric"] == "state"]
        state = json.loads(saved["state"].iloc[-1]) if len(saved) else {}
        ledger = ledger[ledger["metric"] != "state"].sort_values("issued_at").drop_duplicates(["metric", "time_utc"], keep="last")
    return {"features": features, "station": station, "ledger": ledger, "state": state, "analysis": store.read_analysis(),
            "scores": store.read("model_scores"),
            **{name: read(name, 30) for name in ("alerts", "weather_reports", "agent_decisions", "agent_calls", "drift_log")}}


def local(times, form="%d %b, %I:%M %p"):
    return pd.to_datetime(times, utc=True).dt.tz_convert(LAHORE).dt.strftime(form)


def hour_name(time):
    return f"{time.hour % 12 or 12} {'am' if time.hour < 12 else 'pm'}"


try:
    with st.spinner("Loading the latest forecast from Hopsworks"):
        data = load()
except Exception as error:
    st.error(f"The dashboard could not read from Hopsworks ({type(error).__name__}). Check the keys in the app's Secrets, then reload the page.")
    st.stop()

now = pd.Timestamp.now("UTC")
state, analysis, ledger = data["state"], data["analysis"], data["ledger"]


# ---------- Chart helpers ----------

def style(figure, title, height=330, legend=False, **layout):
    figure.update_layout(title={"text": title, "font": {"size": 16, "color": INK, "weight": 600}, "x": 0.02, "y": 0.96, "yanchor": "top"}, height=height,
                         paper_bgcolor="#fff", plot_bgcolor="#fff", font={"family": "DM Sans", "size": 13, "color": SOFT},
                         margin={"l": 54, "r": 22, "t": 88 if legend else 58, "b": 56}, showlegend=legend, hovermode="x unified",
                         legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"}, bargap=0.35, **layout)
    figure.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def show(figure, key):
    st.plotly_chart(figure, key=key, theme=None, config={"displayModeBar": False})


def plain(feature):
    """aqi_mean24 -> AQI, 24 h average"""
    extras = {"lag3": "3 h ago", "lag24": "24 h ago", "mean6": "6 h average", "mean24": "24 h average", "std24": "24 h variation",
              "change1": "change in 1 h"}
    calendar = {"hour_sin": "Hour (sine)", "hour_cos": "Hour (cosine)", "year_sin": "Season (sine)", "year_cos": "Season (cosine)",
                "month_of_year": "Month", "is_weekend": "Weekend", "pm10": "PM10"}
    base, _, extra = feature.rpartition("_")
    if extra not in extras:
        base, extra = feature, None
    name = calendar.get(base) or {"aqi": "AQI"}.get(base) or NAMES.get(base, base.replace("_", " ").capitalize()).split(" (")[0]
    return f"{name}, {extras[extra]}" if extra else name


def table(frame, **config):
    st.dataframe(frame, hide_index=True, column_config=config or None)


tabs = st.tabs(["Forecast", "Agent activity", "Models", "Explore data", "Drift"])


# ---------- 1. Forecast ----------

def forecast_page():
    ahead = ledger[ledger["time_utc"] > now.floor("h")] if len(ledger) else ledger
    if len(ahead) == 0:
        st.info("There is no current forecast. Run the Feature pipeline in GitHub Actions, then reload this page.")
        return
    hours = ahead.pivot(index="time_utc", columns="metric", values="value").dropna().iloc[:24]
    lahore = hours.index.tz_convert(LAHORE)
    alerts = sorted(state.get("active_alerts", {}).values(), key=lambda a: -a["level"])
    reports = data["weather_reports"]
    if len(reports):
        last = reports.iloc[-1]
        when = last["time_utc"].tz_convert(LAHORE)
        by = f"Written by the Weather Report Agent, {when:%d %B}, {hour_name(when)}"
        by += " (ready-made text, because the language model was unavailable)" if last["written_by"] == "template" else ""
        report = {"headline": last["headline"], "body": last["body"], "by": by}
    else:
        report = {"headline": "No report yet", "body": "The first report is written after the agents have run.", "by": ""}
    station, note = data["station"], ""
    if len(station):
        s = station.iloc[-1]
        note = (f"Real AQI stations in Lahore at {hour_name(s['time_utc'].tz_convert(LAHORE))}: middle value {s['station_aqi']:.0f}, "
                f"worst area {s['station_aqi_max']:.0f} (AQICN). Forecasts use Open-Meteo data.")
    content = {"place": "Lahore", "latitude": LATITUDE, "longitude": LONGITUDE, "utc_offset": 5, "note": note, "report": report,
               "alerts": [{"level": a["level_name"], "facts": f"{a['starts']} to {a['ends']}, " + (f"AQI up to {a['peak']:.0f}." if a["unit"] == "AQI" else f"reaching {a['peak']:g} {a['unit']}."),
                           **{k: a[k] for k in ("name", "headline", "public", "sensitive", "outdoor_workers")}} for a in alerts],
               "hours": [{"hour": t.hour, "day": int(t.dayofyear), "weekday": f"{t:%A}", "rain": row["rain_probability"] * 100,
                          **{k: row[k] for k in ("aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "wind_direction")}}
                         for t, (_, row) in zip(lahore, hours.iterrows())]}
    # Text from the LLM must never be able to end the script block, so "<" is written as a code
    safe = json.dumps(content, ensure_ascii=False).replace("<", "\\u003c")
    st.iframe((HERE / "forecast.html").read_text(encoding="utf-8").replace("/*DATA*/null", safe), height="content")

    with st.container(key="detail"):
        st.subheader("The last two days and the next 24 hours")
        past = data["features"].loc[now - pd.Timedelta(hours=48):]
        columns = st.columns(2)
        for i, metric in enumerate(["aqi", "temperature", "rain_probability", "precipitation", "humidity", "uv_index", "wind_speed", "wind_direction"]):
            figure = go.Figure()
            mode = "markers" if metric == "wind_direction" else "lines"  # a line between 359° and 1° would be misleading
            figure.add_scatter(x=past.index.tz_convert(LAHORE), y=past[metric], name="Measured", mode=mode,
                               line={"color": GREY, "width": 2}, marker={"size": 6, "color": GREY})
            figure.add_scatter(x=lahore, y=hours[metric], name="Forecast", mode=mode,
                               line={"color": BLUE, "width": 3}, marker={"size": 7, "color": BLUE})
            with columns[i % 2]:
                show(style(figure, NAMES[metric], 270, legend=i == 0), f"next_{metric}")


# ---------- 2. Agent activity ----------

def all_logs():
    """Everything on this dashboard as CSV and JSON files in one zip."""
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("scores", "ledger", "alerts", "weather_reports", "agent_decisions", "agent_calls", "drift_log", "station"):
            archive.writestr(f"{name}.csv", data[name].to_csv(index=False))
        archive.writestr("features_30_days.csv", data["features"].to_csv())
        archive.writestr("analysis.json", json.dumps(analysis, indent=1))
        archive.writestr("agent_state.json", json.dumps(state, indent=1))
    return memory.getvalue()


def agents_page():
    decisions, calls, alerts, reports = data["agent_decisions"], data["agent_calls"], data["alerts"], data["weather_reports"]
    st.header("Agent activity")
    if not len(decisions):
        st.info("The agents have not run yet. Run the Feature pipeline in GitHub Actions.")
        return
    latest = decisions[decisions["time_utc"] == decisions["time_utc"].max()]
    st.write(f"Latest run: {local(latest['time_utc']).iloc[0]}, Lahore time")
    columns = st.columns(4)
    for column, name in zip(columns, ["Forecast", "Alert", "Drift", "Weather report"]):
        with column.container(border=True, height=210, key=f"card_{name.split()[0]}"):
            row = latest[latest["agent"] == name]
            st.subheader(name)
            if len(row):
                st.write(row["decision"].iloc[0] if row["status"].iloc[0] == "ok" else f":red[Failed.] {row['decision'].iloc[0]}")
            else:
                st.write("Not needed in this run. Reports are written once a day and after a new alert.")

    st.subheader("Alerts")
    if len(alerts):
        for _, a in alerts.iloc[::-1].head(8).iterrows():
            with st.expander(f"{local(pd.Series([a['time_utc']])).iloc[0]}, {a['headline']}"):
                st.markdown(f"**Level:** {a['level_name']}, {a['starts']} to {a['ends']}")
                for column, title, text in zip(st.columns(3), ("General public", "Sensitive groups", "Outdoor workers"),
                                               (a["public"], a["sensitive"], a["outdoor_workers"])):
                    column.markdown(f"**{title}**")
                    column.text(text)
                st.caption(f"Text written by {a['written_by']}. The danger itself was decided by a fixed rule.")
    else:
        st.write("No alerts in the last 30 days.")

    st.subheader("Language model calls")
    if len(calls):
        ok, bad = calls[calls["status"] == "ok"], calls[calls["status"] != "ok"]
        columns = st.columns(4)
        columns[0].metric("Calls in 30 days", len(calls), border=True)
        columns[1].metric("Answered well", f"{len(ok) / len(calls):.0%}", border=True)
        columns[2].metric("Failed or rejected", len(bad), border=True)
        columns[3].metric("Typical answer time", f"{ok['latency_seconds'].median():.1f} s" if len(ok) else "None", border=True)
        st.markdown("**Failure log**")
        if len(bad):
            table(pd.DataFrame({"Time": local(bad["time_utc"]), "Agent": bad["agent"], "Model": bad["model"], "Result": bad["status"],
                                "Reason": bad["problem"], "Seconds": bad["latency_seconds"]}).iloc[::-1])
        else:
            st.write("No failed calls.")
        with st.expander("Every call, with prompt and answer"):
            table(pd.DataFrame({"Time": local(calls["time_utc"]), "Agent": calls["agent"], "Model": calls["model"], "Result": calls["status"],
                                "Seconds": calls["latency_seconds"], "Prompt": calls["prompt"], "Answer": calls["response"]}).iloc[::-1])
    else:
        st.write("No calls yet.")

    with st.expander("Earlier weather reports"):
        for _, r in reports.iloc[::-1].head(10).iterrows():
            st.markdown(f"**{local(pd.Series([r['time_utc']])).iloc[0]}**")
            st.text(f"{r['headline']}\n\n{r['body']}")
    with st.expander("Every decision in the last 30 days"):
        table(pd.DataFrame({"Time": local(decisions["time_utc"]), "Agent": decisions["agent"], "Decision": decisions["decision"],
                            "Status": decisions["status"], "Seconds": decisions["seconds"]}).iloc[::-1])
    st.download_button("Download all scores and logs", all_logs(), "agentweather_logs.zip", "application/zip")


# ---------- 3. Models ----------

def models_page():
    champions, scores = analysis.get("champions"), data["scores"]
    st.header("Models")
    if not champions or not len(scores):
        st.info("No models yet. Run the Training pipeline in GitHub Actions.")
        return
    st.write("Four models compete for each metric. The one with the smallest average error over four periods becomes the champion, "
             "and a new model replaces it only by scoring better.")
    rows = [{"Metric": NAMES[m], "Champion": FAMILIES[c["family"]], "Version": c["version"], "Its error (RMSE)": c["validation_rmse"],
             "Same as yesterday": c["baseline_rmse"], "Better by": 100 * (1 - c["validation_rmse"] / c["baseline_rmse"]),
             "Trained until": c["trained_until"]} for m, c in champions.items()]
    number = st.column_config.NumberColumn
    table(pd.DataFrame(rows), **{"Its error (RMSE)": number(format="%.3f"), "Same as yesterday": number(format="%.3f"), "Better by": number(format="%.0f%%")})

    st.subheader("Compare the models")
    metric = st.selectbox("Metric", list(champions), format_func=NAMES.get, key="metric")
    newest = scores[(scores["time_utc"] == scores["time_utc"].max()) & (scores["metric"] == metric)]
    validation = newest[newest["part"] == "validation"].set_index("family").reindex(FAMILIES)
    left, right = st.columns(2)
    best = validation["rmse"].drop("baseline").idxmin()
    figure = go.Figure(go.Bar(x=[FAMILIES[f] for f in validation.index], y=validation["rmse"], text=validation["rmse"].round(3), textposition="outside",
                              cliponaxis=False, marker={"color": [BLUE if f == best else "#c3d3df" for f in validation.index], "cornerradius": 4}))
    with left:
        show(style(figure, "Average error in validation (lower is better)"), "families")
    shap = analysis.get(f"shap_{metric}")
    if shap:
        top = shap["importance"][:10][::-1]
        figure = go.Figure(go.Bar(x=[v for _, v in top], y=[plain(n) + " " for n, _ in top], orientation="h",
                                  marker={"color": BLUE, "cornerradius": 4}))
        with right:
            show(style(figure, "What the model looks at most (SHAP)").update_layout(margin={"l": 200}, hovermode="closest"), "shap")
        latest = shap["latest"]
        pushes = latest["pushes"][:8][::-1]
        figure = go.Figure(go.Bar(x=[p for _, _, p in pushes], y=[f"{plain(n)} = {v:g} " for n, v, _ in pushes], orientation="h",
                                  marker={"color": [ORANGE if p > 0 else BLUE for _, _, p in pushes], "cornerradius": 4}))
        figure.add_vline(x=0, line={"color": SOFT, "width": 1})
        when = pd.Timestamp(latest["for_hour"]).tz_convert(LAHORE)
        show(style(figure, f"One forecast explained: {when:%d %b}, {hour_name(when)}", 350).update_layout(margin={"l": 270}, hovermode="closest"), "local")
        note = (f"The average is {latest['average']:.2f}. Orange pushes this forecast up and blue pulls it down, ending at {latest['prediction']:.2f} "
                f"for {plain(latest['target'])}. ")
        if shap["explained_model"] != shap["champion"]:
            note += (f"SHAP is shown for {FAMILIES[shap['explained_model']]}, the best model it can explain exactly. "
                     f"The champion for this metric is {FAMILIES[shap['champion']]}.")
        st.caption(note)
    with st.expander("All scores: every fold and the final test"):
        parts = newest.assign(Model=newest["family"].map(FAMILIES)).sort_values(["part", "rmse"])
        table(parts[["part", "Model", "rmse", "mae", "r2", "hours", "from_date", "to_date"]].rename(
            columns={"part": "Part", "rmse": "RMSE", "mae": "MAE", "r2": "R²", "hours": "Hours", "from_date": "From", "to_date": "To"}),
            **{c: number(format="%.3f") for c in ("RMSE", "MAE", "R²")})
        st.caption("R² is empty when the real value never changed, for example two weeks without rain.")


# ---------- 4. Explore data ----------

def data_page():
    eda = analysis.get("eda")
    st.header("Explore data")
    if not eda:
        st.info("The analysis has not run yet. Run the Training pipeline in GitHub Actions.")
        return
    st.write(f"{eda['rows']:,} hours of Lahore's weather, from {eda['from'][:10]} to {eda['to'][:10]}")
    with st.container(border=True, key="card_findings"):
        st.subheader("What we found")
        st.markdown("\n".join(f"- {line}" for line in eda["findings"]))
    metric = st.selectbox("Metric", list(eda["summary"]), format_func=NAMES.get, key="eda_metric")
    left, right = st.columns(2)
    with left:
        figure = go.Figure(go.Bar(x=MONTHS, y=eda["by_month"][metric], marker={"color": BLUE, "cornerradius": 4}))
        show(style(figure, "Average in each month"), "month")
    with right:
        names = [hour_name(pd.Timestamp(2026, 1, 1, h)) for h in range(24)]
        figure = go.Figure()
        figure.add_scatter(x=names, y=eda["by_hour_winter"][metric], name="November to February", line={"color": BLUE, "width": 3})
        figure.add_scatter(x=names, y=eda["by_hour_summer"][metric], name="March to October", line={"color": ORANGE, "width": 3})
        figure.update_xaxes(tickvals=names[::3])
        show(style(figure, "Typical day", legend=True), "day")
    left, right = st.columns(2)
    with left:
        figure = go.Figure(go.Scatter(y=eda["autocorrelation"][metric], line={"color": BLUE, "width": 3}))
        figure.add_vline(x=24, line={"color": SOFT, "width": 1, "dash": "dash"})
        figure.update_xaxes(title="Hours earlier", tickvals=list(range(0, 73, 12)))
        show(style(figure, "How similar is it to earlier hours? (1 = the same)"), "auto")
    with right:
        s = eda["summary"][metric]
        labels = {"mean": "Average", "median": "Middle value", "std": "Typical spread", "min": "Lowest", "p95": "Higher only 5% of the time",
                  "max": "Highest", "missing_percent": "Missing (%)", "same_as_yesterday": "Link with the same hour yesterday"}
        table(pd.DataFrame({"Fact": labels.values(), "Value": [s[k] for k in labels]}), Value=st.column_config.NumberColumn(format="%.2f"))

    st.subheader("Air quality in detail")
    left, right = st.columns(2)
    with left:
        figure = go.Figure()
        for (band, values), color in zip(eda["aqi_bands"].items(), ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]):
            figure.add_bar(x=MONTHS, y=values, name=band, marker={"color": color, "line": {"color": "#fff", "width": 1.5}})
        figure.update_yaxes(range=[0, 100], ticksuffix="%")
        show(style(figure, "How often each AQI level occurs", 420, legend=True, barmode="stack").update_layout(margin={"t": 130}), "bands")
    with right:
        rain = eda["rain_effect"]
        figure = go.Figure(go.Scatter(x=list(range(-24, 49)), y=rain["aqi"], line={"color": BLUE, "width": 3}))
        figure.add_vline(x=0, line={"color": SOFT, "width": 1, "dash": "dash"})
        figure.update_xaxes(title="Hours from the start of rain", tickvals=list(range(-24, 49, 12)))
        show(style(figure, f"Average AQI around the start of rain ({rain['events']} events)", 420), "rain")
    left, right = st.columns(2)
    with left:
        figure = go.Figure(go.Bar(x=eda["wind"]["directions"], y=eda["wind"]["aqi"], marker={"color": BLUE, "cornerradius": 4}))
        show(style(figure, "Average AQI by where the wind comes from", 420), "wind")
    with right:
        c = eda["correlation"]
        names = [NAMES[n].split(" (")[0] for n in c["names"]]
        figure = go.Figure(go.Heatmap(x=names, y=names, z=c["values"], zmin=-1, zmax=1, texttemplate="%{z:.1f}", textfont={"size": 11},
                                      colorscale=[[0, "#ec4647"], [0.5, "#f2f2f2"], [1, "#257de0"]], showscale=False))
        figure.update_yaxes(autorange="reversed")
        show(style(figure, "Which measurements move together", 420).update_layout(margin={"l": 120, "b": 90}, hovermode="closest"), "corr")


# ---------- 5. Drift ----------

def drift_page():
    st.header("Drift")
    st.write("The Drift Agent checks every hour whether this week still looks like the training data (data drift), and whether recent forecasts "
             "are worse than usual (model drift). Crossing a limit starts an extra training run, at most once a day.")
    scores = state.get("drift_scores")
    if not scores:
        st.info("No drift check yet. It runs with the agents every hour.")
        return
    left, right = st.columns(2)
    for column, kind, title in ((left, "data", "Data drift"), (right, "model", "Model drift")):
        with column:
            rows = scores[kind]
            if not rows:
                st.info("Model drift needs at least 24 finished forecasts per metric. The first results appear about a day after the first forecast.")
                continue
            share = {m: 100 * s["score"] / s["limit"] if s["limit"] else 0 for m, s in rows.items()}
            order = sorted(share, key=share.get)
            figure = go.Figure(go.Bar(x=[share[m] for m in order], y=[NAMES[m].split(" (")[0] + " " for m in order], orientation="h",
                                      text=[f"{share[m]:.0f}%{' over the limit' if share[m] > 100 else ''}" for m in order], textposition="outside",
                                      cliponaxis=False, marker={"color": [ORANGE if share[m] > 100 else BLUE for m in order], "cornerradius": 4}))
            figure.add_vline(x=100, line={"color": SOFT, "width": 1.5, "dash": "dash"}, annotation_text="Limit", annotation_position="top")
            figure.update_xaxes(range=[0, max(130, max(share.values()) * 1.3)], ticksuffix="%")
            show(style(figure, f"{title}: how close to the limit", 370).update_layout(margin={"l": 130, "t": 76}, hovermode="closest"), f"drift_{kind}")

    st.subheader("Forecast against reality")
    done = ledger[ledger["time_utc"] <= now] if len(ledger) else ledger
    if len(done):
        metric = st.selectbox("Metric", sorted(done["metric"].unique(), key=list(NAMES).index), format_func=NAMES.get, key="drift_metric")
        made = done[done["metric"] == metric].set_index("time_utc")["value"].sort_index()
        real = data["features"][metric].reindex(made.index)
        figure = go.Figure()
        mode = "markers" if metric == "wind_direction" else "lines"
        figure.add_scatter(x=made.index.tz_convert(LAHORE), y=real, name="What happened", mode=mode, line={"color": GREY, "width": 3}, marker={"color": GREY})
        figure.add_scatter(x=made.index.tz_convert(LAHORE), y=made, name="Our forecast", mode=mode, line={"color": BLUE, "width": 3}, marker={"color": BLUE})
        show(style(figure, NAMES[metric], legend=True), "reality")
        if metric != "wind_direction" and real.notna().any():
            st.caption(f"Average miss over {int(real.notna().sum())} finished hours: {np.abs(made - real).mean():.2f}")
    else:
        st.write("No forecast has reached its hour yet.")

    st.subheader("Drift events")
    log = data["drift_log"]
    if len(log):
        table(pd.DataFrame({"Time": local(log["time_utc"]), "Metric": log["metric"].map(NAMES), "Type": log["drift_type"] + " drift", "Score": log["score"],
                            "Limit": log["threshold"], "Action": log["action"]}).iloc[::-1])
    else:
        st.write("No drift has been found in the last 30 days.")


with tabs[0]:
    forecast_page()
for tab, key, page in zip(tabs[1:], ["agents", "models", "data", "drift"], [agents_page, models_page, data_page, drift_page]):
    with tab, st.container(key=key):
        page()
