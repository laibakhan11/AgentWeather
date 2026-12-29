# AgentWeather Lahore

Forecasts air quality, temperature, rain, humidity, UV and wind in Lahore for the next 24 hours. The system runs by itself: it collects data every hour, retrains its models every day, and four agents turn the forecast into alerts and a news-style weather report.

**Live dashboard:** https://agentweather-laiba.streamlit.app

Final project for the 10Pearls SHINE Internship, Cohort 10, Data Science track.

## How it works

```mermaid
flowchart LR
    A[Open-Meteo<br>OpenWeather<br>AQICN] -->|every hour| B[Feature pipeline]
    B --> C[(Hopsworks<br>Feature Store and<br>Model Registry)]
    C -->|every day| D[Training pipeline]
    D -->|best models| C
    C --> E[Forecast Agent]
    E --> F[Alert Agent]
    F --> G[Drift Agent]
    G --> H[Weather Report Agent]
    G -.->|drift: retrain| D
    H --> C
    C --> I[Dashboard]
```

1. **Feature pipeline** (hourly): collects the data, fills gaps, calculates the US AQI and adds lags, averages and calendar features.
2. **Training pipeline** (daily, and when drift is found): compares SARIMAX, Ridge, Random Forest and an LSTM with the simple baseline "same as 24 hours ago", using forward chaining. The best model for each metric is kept, and it is replaced only by a model that scores better.
3. **Agents** (hourly, one LangGraph graph): forecast, alert, drift check and weather report. Fixed rules decide what is dangerous. The language model only writes the text, every number it writes is checked against the forecast, and a ready-made text is used if it fails.

## First results

Average error (RMSE) over four validation periods of 15 days, 15 October to 14 December 2026. The table on the dashboard is always up to date.

| Metric | Same as yesterday | Best model | Its error | Better by |
|---|---|---|---|---|
| AQI | 42.25 | Ridge | 38.45 | 9% |
| Temperature (°C) | 1.01 | Random Forest | 0.93 | 8% |
| Rain amount (mm) | 0.092 | LSTM | 0.089 | 3% |
| Chance of rain (0 to 1) | 0.185 | LSTM | 0.142 | 23% |
| Humidity (%) | 6.82 | Random Forest | 6.13 | 10% |
| UV index | 0.275 | Random Forest | 0.248 | 10% |
| Wind speed (km/h) | 2.58 | Ridge | 2.01 | 22% |
| Wind direction (degrees) | 74.7 | Ridge | 63.2 | 15% |

## Project structure

```
.github/workflows/   hourly and daily automation
source/
  config.py          city, dates and other settings
  fetch.py           calls the three weather APIs
  features.py        combines, cleans and adds features and targets
  pipeline.py        runs the feature pipeline
  models.py          the four models and the baseline
  train.py           compares the models and saves the champions
  eda.py             charts and findings from the data
  drift.py           compares live data with the training data
  rules.py           danger limits and ready-made advice
  llm.py             language model calls, checks and log
  agents.py          the four agents
  store.py           reads and writes Hopsworks
dashboard/           Streamlit app
reports/             project report
```

## Run it yourself

You need free accounts at Hopsworks, OpenWeather, AQICN and Groq. Open-Meteo needs no key.

1. Create a file named `.env` in the project folder:

   ```
   OPENWEATHER_API_KEY=
   AQICN_TOKEN=
   GROQ_API_KEY=
   HOPSWORKS_API_KEY=
   HOPSWORKS_HOST=eu-west.cloud.hopsworks.ai
   HOPSWORKS_PROJECT=your_project
   ```

2. Install and look at the last 7 days of data. This saves nothing to Hopsworks.

   ```
   pip install -r requirements.txt
   python source/pipeline.py --preview
   ```

3. For the full system, add the four keys as GitHub Actions secrets and set your own Hopsworks host and project in the two workflow files. In the Actions tab, run **Feature pipeline** with the start date `2023-01-01`, then **Training pipeline**, then **Feature pipeline** again without a date.

4. Open the dashboard:

   ```
   pip install -r dashboard/requirements.txt
   streamlit run dashboard/app.py
   ```

Saving to Hopsworks needs Linux or macOS (see below).

## Hopsworks: issues and decisions

Hopsworks is used for both the Feature Store and the Model Registry. Other students in the cohort reported payment prompts and login loops, so MongoDB Atlas with MLflow on DagsHub was considered as an alternative. It was not needed, because the free plan worked for this project. These issues did come up:

| Issue | Solution |
|---|---|
| The newest client (5.3) gave a warning that it may not match the server (5.2) | The client is pinned to version 5.2 |
| Writing directly to Delta tables needs a package that is not available for Windows | All writing runs on GitHub Actions, which uses Linux. On Windows, `--preview` saves a CSV instead |
| The free plan allows one project | All tables and models share that project |

## Data sources

- [Open-Meteo](https://open-meteo.com): weather, pollutants (CAMS) and UV. Main source for both history and live data, so the models see the same kind of data in training and in use.
- [OpenWeather](https://openweathermap.org): backup when Open-Meteo is missing a value.
- [AQICN](https://aqicn.org): readings from real stations in Lahore, shown for comparison only, because the feed has no history.
