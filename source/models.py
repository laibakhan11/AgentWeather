"""The forecasting models. Each one is used in the same way:

    model.fit(table, answers)       learn from the past
    model.predict(table, hours)     for each hour, predict the value 24 hours later
"""
import numpy as np
import pandas as pd

from config import HORIZON
from features import CALENDAR, FEATURES, SIGNALS, TARGETS

# metric -> the target columns it needs, and the values that are possible
METRICS = {
    "aqi": (["aqi"], 0, 500),
    "temperature": (["temperature"], -30, 60),
    "precipitation": (["precipitation"], 0, 300),
    "rain_probability": (["rain"], 0, 1),
    "humidity": (["humidity"], 0, 100),
    "uv_index": (["uv_index"], 0, 20),
    "wind_speed": (["wind_speed"], 0, 250),
    "wind_direction": (["wind_u", "wind_v"], None, None),
}


def to_metric(metric, columns):
    """Turn target columns into the final value: keep it in its possible range, or make u and v a compass angle."""
    targets, low, high = METRICS[metric]
    if metric == "wind_direction":
        return np.degrees(np.arctan2(-columns["wind_u"], -columns["wind_v"])) % 360
    return columns[targets[0]].clip(low, high)


def score(metric, real, predicted):
    """RMSE, MAE and R² on the hours where the real value is known."""
    known = real.notna() & predicted.notna()
    real, predicted = real[known], predicted[known]
    if len(real) == 0:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan, "hours": 0}
    error = predicted - real
    if metric == "wind_direction":
        error = (error + 180) % 360 - 180  # 350° and 10° are 20° apart, not 340°
        a, p = np.radians(real), np.radians(predicted)
        missed = ((np.sin(p) - np.sin(a)) ** 2 + (np.cos(p) - np.cos(a)) ** 2).sum()
        total = ((np.sin(a) - np.sin(a).mean()) ** 2 + (np.cos(a) - np.cos(a).mean()) ** 2).sum()
    else:
        missed, total = (error ** 2).sum(), ((real - real.mean()) ** 2).sum()
    return {"rmse": float(np.sqrt((error ** 2).mean())), "mae": float(error.abs().mean()),
            "r2": float(1 - missed / total) if total > 1e-9 else np.nan,  # no variation, e.g. two dry weeks
            "hours": int(len(real))}


class Baseline:
    """Tomorrow will be the same as today. Every real model has to beat this."""
    name = "baseline"

    def fit(self, table, answers):
        return self

    def predict(self, table, hours):
        return table.loc[hours, TARGETS]


class Ridge:
    """Classical ML: every column gets a weight. Weights are kept small so it does not over-learn."""
    name = "ridge"

    def fit(self, table, answers):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge as SkRidge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.models = {}
        for target in answers:
            y = answers[target].dropna()
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler(), SkRidge(alpha=100.0))
            self.models[target] = model.fit(table.loc[y.index, FEATURES], y)
        return self

    def predict(self, table, hours):
        x = table.loc[hours, FEATURES]
        return pd.DataFrame({t: m.predict(x) for t, m in self.models.items()}, index=hours)


class RandomForest(Ridge):
    """Classical ML: many decision trees, each trained on a random part of the data, then averaged."""
    name = "random_forest"

    def fit(self, table, answers):
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        self.models = {}
        for target in answers:
            y = answers[target].dropna()
            forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=8, max_features=0.3,
                                           max_samples=0.3, n_jobs=-1, random_state=42)
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), forest)
            self.models[target] = model.fit(table.loc[y.index, FEATURES].astype("float32"), y)
        return self


class Sarimax:
    """Statistical: continues the recent pattern of one series, with a daily cycle as extra input.

    The daily cycle is given as sine and cosine waves (Fourier terms) and the seasonal part
    looks at the same hour yesterday.
    """
    name = "sarimax"
    FIT_DAYS = 60      # recent weeks only: last summer says little about this winter
    WARMUP_HOURS = 24 * 21

    @staticmethod
    def _daily_cycle(hours):
        angle = 2 * np.pi * hours.hour.to_numpy() / 24
        waves = [np.ones(len(hours))]
        for k in (1, 2, 3):
            waves += [np.sin(k * angle), np.cos(k * angle)]
        return np.column_stack(waves)

    def _model(self, series):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        return SARIMAX(series.to_numpy(float), exog=self._daily_cycle(series.index),
                       order=(1, 0, 1), seasonal_order=(1, 0, 0, 24))

    def fit(self, table, answers):
        import warnings
        self.params, self.scale = {}, {}
        for target in answers:
            series = table[target].iloc[-24 * self.FIT_DAYS:]
            self.scale[target] = float(series.std()) or 1.0  # e.g. no rain at all in this period
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.params[target] = self._model(series / self.scale[target]).fit(disp=False, maxiter=25).params
        return self

    def predict(self, table, hours):
        result = {}
        part = table.loc[hours.min() - pd.Timedelta(hours=self.WARMUP_HOURS):hours.max()]
        where = part.index.get_indexer(hours)
        future_cycle = self._daily_cycle(hours + pd.Timedelta(hours=HORIZON))
        for target, params in self.params.items():
            fitted = self._model(part[target] / self.scale[target]).filter(params)
            space = fitted.filter_results
            # What the model knows after each hour, moved 24 hours forward, using nothing later than that hour
            steps = np.linalg.matrix_power(space.transition[:, :, 0], HORIZON)
            pattern = space.design[:, :, 0] @ steps @ space.filtered_state[:, where]
            level = future_cycle @ params[:future_cycle.shape[1]]
            result[target] = (pattern[0] + level) * self.scale[target]
        return pd.DataFrame(result, index=hours)


class Lstm:
    """Deep learning: a neural network that reads the last 48 hours in order. One network predicts all targets."""
    name = "lstm"
    WINDOW = 48
    INPUTS = SIGNALS + [c for c in CALENDAR if c not in ("month_of_year", "is_weekend")]
    EPOCHS = 12

    def _network(self):
        import torch

        class Network(torch.nn.Module):
            def __init__(self, inputs, outputs, today):
                super().__init__()
                self.lstm = torch.nn.LSTM(inputs, 64, batch_first=True)
                self.out = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(64, outputs))
                self.keep = torch.nn.Parameter(torch.full((outputs,), 0.5))  # how much of today's value to carry over
                self.today = today

            def forward(self, x):
                return self.out(self.lstm(x)[0][:, -1]) + self.keep * x[:, -1, self.today]

        return Network(len(self.INPUTS), len(self.targets), [self.INPUTS.index(t) for t in self.targets])

    def _windows(self, table, hours):
        import torch
        x = ((table[self.INPUTS] - self.mean) / self.std).ffill().fillna(0).to_numpy("float32")
        x = np.vstack([np.zeros((self.WINDOW - 1, x.shape[1]), "float32"), x])
        windows = np.lib.stride_tricks.sliding_window_view(x, self.WINDOW, axis=0)[table.index.get_indexer(hours)]
        return torch.from_numpy(windows.transpose(0, 2, 1).copy())

    def fit(self, table, answers):
        import torch
        torch.manual_seed(42)
        self.targets = list(answers)
        past = table.loc[answers.index, self.INPUTS]
        self.mean, self.std = past.mean(), past.std().replace(0, 1).fillna(1)  # from training data only
        goal = ((answers - self.mean[self.targets]) / self.std[self.targets])
        # The last 10% of the training data decides when to stop. Validation data is never touched here.
        cut = answers.index[int(len(answers) * 0.9)]
        learn, check = answers.index[answers.index < cut - pd.Timedelta(hours=HORIZON)][::2], answers.index[answers.index >= cut]
        x, y = self._windows(table, learn), torch.from_numpy(goal.loc[learn].to_numpy("float32"))
        x_check, y_check = self._windows(table, check), torch.from_numpy(goal.loc[check].to_numpy("float32"))

        def loss_of(predicted, real):
            known = ~torch.isnan(real)
            return ((predicted - torch.nan_to_num(real)) ** 2)[known].mean()

        network = self._network()
        optimizer = torch.optim.Adam(network.parameters(), lr=2e-3, weight_decay=1e-5)
        best, waited = float("inf"), 0
        for _ in range(self.EPOCHS):
            network.train()
            for batch in torch.randperm(len(x)).split(256):
                optimizer.zero_grad()
                loss_of(network(x[batch]), y[batch]).backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimizer.step()
            network.eval()
            with torch.no_grad():
                loss = loss_of(network(x_check), y_check).item()
            if loss < best:
                best, waited = loss, 0
                self.weights = {k: v.clone() for k, v in network.state_dict().items()}
            else:
                waited += 1
                if waited == 3:
                    break
        return self

    def predict(self, table, hours):
        import torch
        network = self._network()
        network.load_state_dict(self.weights)
        network.eval()
        table = table.loc[hours.min() - pd.Timedelta(hours=self.WINDOW + 24):hours.max()]
        with torch.no_grad():
            scaled = network(self._windows(table, hours)).numpy()
        return pd.DataFrame(scaled, index=hours, columns=self.targets) * self.std[self.targets] + self.mean[self.targets]


FAMILIES = [Sarimax, Ridge, RandomForest, Lstm]


def keep_only(model, metric):
    """A small copy of a model that can predict just one metric. This is what we save."""
    import copy
    small, targets = copy.copy(model), METRICS[metric][0]
    if hasattr(model, "models"):
        small.models = {t: model.models[t] for t in targets}
    if hasattr(model, "params"):
        small.params = {t: model.params[t] for t in targets}
        small.scale = {t: model.scale[t] for t in targets}
    return small
