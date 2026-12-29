"""Training pipeline: compare the models, keep the best one for each metric.

1. Read features and answers from the Feature Store
2. Forward chaining: 4 folds of 15 days, always training on the past and testing on what came next
3. The model with the lowest average RMSE wins each metric (the challenger)
4. Check it on the last 14 days, which were not used in step 2 or 3
5. It replaces the current model (the champion) only if its RMSE on those days is lower
"""
import numpy as np
import pandas as pd

from config import HORIZON
from drift import build_reference
from features import FEATURES, TARGETS
from models import FAMILIES, METRICS, Baseline, keep_only, score, to_metric
from store import FeatureStore, ModelStore

FOLDS, FOLD_DAYS, TEST_DAYS = 4, 15, 14
GAP = pd.Timedelta(hours=HORIZON)
DAY = pd.Timedelta(days=1)


def load_data(store):
    """One row per hour, without holes in the time index."""
    table = store.read("weather_features").set_index("time_utc")
    answers = store.read("weather_targets").set_index("time_utc")
    table = table[~table.index.duplicated(keep="last")].asfreq("h")
    answers.columns = [c.removeprefix("target_") for c in answers.columns]
    answers = answers[~answers.index.duplicated(keep="last")][TARGETS]
    usable = table.index[table[FEATURES].notna().mean(axis=1) > 0.9]  # leaves out the first hours and long gaps
    return table, answers.loc[answers.index.intersection(usable)]


def make_folds(answers):
    """[(name, first hour, last hour)] for the 4 folds and the final test."""
    end = answers.index.max() + pd.Timedelta(hours=1)
    test_start = end - TEST_DAYS * DAY
    parts = []
    for i in range(FOLDS):
        start = test_start - (FOLDS - i) * FOLD_DAYS * DAY
        parts.append((f"fold {i + 1}", start, start + FOLD_DAYS * DAY))
    return parts + [("test", test_start, end)]


def fit_on_past(family, table, answers, start):
    """Train with only what was known at `start`. Answers look 24 hours ahead, so we stop 24 hours earlier."""
    return family().fit(table[table.index < start], answers[answers.index < start - GAP])


def compare(table, answers, parts):
    """Train and score every family on every part. Returns scores, predictions and the final fitted models."""
    rows, predictions, final = [], {}, {}
    for part, start, end in parts:
        hours = answers.index[(answers.index >= start) & (answers.index < end)]
        print(f"{part}: train before {start:%Y-%m-%d}, evaluate {start:%Y-%m-%d} to {end:%Y-%m-%d}", flush=True)
        for family in [Baseline] + FAMILIES:
            model = fit_on_past(family, table, answers, start)
            predicted = model.predict(table, hours)
            if part == "test":
                final[family.name] = model
            for metric in METRICS:
                real, guess = to_metric(metric, answers.loc[hours]), to_metric(metric, predicted)
                predictions[part, family.name, metric] = pd.DataFrame({"real": real, "predicted": guess})
                rows.append({"metric": metric, "family": family.name, "part": part, **score(metric, real, guess),
                             "from_date": f"{start:%Y-%m-%d}", "to_date": f"{end:%Y-%m-%d}"})
    scores = pd.DataFrame(rows)
    average = (scores[scores["part"] != "test"].groupby(["metric", "family"], as_index=False)
               .agg({"rmse": "mean", "mae": "mean", "r2": "mean", "hours": "sum", "from_date": "min", "to_date": "max"})
               .assign(part="validation"))
    return pd.concat([scores, average], ignore_index=True), predictions, final


def usual_error_limit(metric, family, predictions):
    """Highest 3-day RMSE that is still normal. Above it, the Drift Agent reports model drift."""
    three_days = []
    for (part, name, m), table in predictions.items():
        if name == family and m == metric and part != "test":
            three_days += [score(metric, chunk["real"], chunk["predicted"])["rmse"]
                           for i in range(0, len(table) - 71, 24) for chunk in [table.iloc[i:i + 72]]]
    return float(np.nanquantile(three_days, 0.95))


def choose_champions(table, answers, scores, predictions, final, models, parts):
    """Challenger against champion, on the same 14 days that neither of them was trained on."""
    _, test_start, test_end = parts[-1]
    hours = answers.index[answers.index >= test_start]
    summary = {}
    for metric in METRICS:
        validation = scores[(scores["metric"] == metric) & (scores["part"] == "validation")].set_index("family")
        family = validation["rmse"].drop("baseline").idxmin()
        real = to_metric(metric, answers.loc[hours])
        new = score(metric, real, to_metric(metric, final[family].predict(table, hours)))
        champion, info = models.load(metric)
        if champion is None:
            old, promoted = None, True
        else:
            old = score(metric, real, to_metric(metric, champion.predict(table, hours)))
            promoted = new["rmse"] < old["rmse"]
        if promoted:
            validation_rmse = float(validation.loc[family, "rmse"])
            info = {"family": family, "trained_until": f"{test_start - GAP:%Y-%m-%d}",
                    "validation_rmse": validation_rmse, "validation_mae": float(validation.loc[family, "mae"]),
                    "baseline_rmse": float(validation.loc["baseline", "rmse"]),
                    "drift_limit": max(1.5 * validation_rmse, usual_error_limit(metric, family, predictions))}
            info["version"] = models.save(metric, keep_only(final[family], metric), info,
                                          {"validation_rmse": validation_rmse, "test_rmse": new["rmse"],
                                           "test_mae": new["mae"], "test_r2": new["r2"]})
        summary[metric] = {**info, "challenger": family, "challenger_rmse": new["rmse"],
                           "previous_rmse": old["rmse"] if old else None, "promoted": promoted,
                           "test_from": f"{test_start:%Y-%m-%d}", "test_to": f"{test_end:%Y-%m-%d}"}
        before = f"champion {old['rmse']:.3f}" if old else "no champion yet"
        print(f"  {metric}: {family} {new['rmse']:.3f}, {before} -> {'NEW CHAMPION' if promoted else 'champion stays'}")
    return summary


def explain(table, answers, scores, final, champions):
    """SHAP: how much did each column push the predictions up or down?

    SHAP values are exact and fast for Ridge and Random Forest, so we explain the better of those two,
    and say so when the champion is another family.
    """
    import shap
    hours = answers.index[-24 * TEST_DAYS:]
    sample = table.loc[hours, FEATURES].sample(150, random_state=42)
    latest = table[FEATURES].dropna().iloc[[-1]]
    background = table.loc[answers.index[:-24 * TEST_DAYS], FEATURES].sample(500, random_state=42)
    results = {}
    for metric, (targets, _, _) in METRICS.items():
        validation = scores[(scores["metric"] == metric) & (scores["part"] == "validation")].set_index("family")["rmse"]
        family = validation[["ridge", "random_forest"]].idxmin()
        importance, local, base, value = 0, None, None, None
        for target in targets:
            pipeline = final[family].models[target]
            prepare, model = pipeline[:-1], pipeline[-1]

            def ready(x):
                return prepare.transform(x.astype("float32") if family == "random_forest" else x)
            if family == "random_forest":
                explainer = shap.TreeExplainer(model)
            else:
                explainer = shap.LinearExplainer(model, ready(background))
            importance = importance + np.abs(explainer.shap_values(ready(sample))).mean(axis=0)
            if local is None:
                local = explainer.shap_values(ready(latest))[0]
                base = float(np.ravel(explainer.expected_value)[0])
                value = float(pipeline.predict(latest.astype("float32") if family == "random_forest" else latest)[0])
        order = np.argsort(importance)[::-1][:12]
        pushes = np.argsort(np.abs(local))[::-1][:10]
        results[f"shap_{metric}"] = {
            "explained_model": family, "champion": champions[metric]["family"],
            "importance": [[FEATURES[i], round(float(importance[i]), 4)] for i in order],
            "latest": {"for_hour": str(latest.index[0] + GAP), "target": targets[0], "average": base, "prediction": value,
                       "pushes": [[FEATURES[i], round(float(latest.iloc[0, i]), 2), round(float(local[i]), 4)]
                                  for i in pushes]}}
    return results


def main():
    store = FeatureStore()
    models = ModelStore(store.project)
    table, answers = load_data(store)
    print(f"{len(answers)} training rows, {answers.index.min():%Y-%m-%d} to {answers.index.max():%Y-%m-%d}")
    if len(answers) < 24 * 200:
        raise SystemExit("Not enough history yet. Run the feature pipeline with a start date first.")

    parts = make_folds(answers)
    scores, predictions, final = compare(table, answers, parts)
    print("\nAverage validation RMSE (lower is better)")
    print(scores[scores["part"] == "validation"].pivot(index="metric", columns="family", values="rmse").round(3).to_string())
    print("\nChallenger against champion, last 14 days")
    champions = choose_champions(table, answers, scores, predictions, final, models, parts)

    store.save("model_scores", scores.assign(time_utc=pd.Timestamp.now("UTC").floor("s")))
    training_rows = table[table.index < parts[-1][1]]
    store.save_analysis({"champions": champions,
                         "drift_reference": build_reference(training_rows, table.index[-1]),
                         **explain(table, answers, scores, final, champions)})


if __name__ == "__main__":
    main()
