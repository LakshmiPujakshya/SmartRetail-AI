import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURES = ["dayofweek", "month", "dayofyear", "promotion", "price",
            "lag_7", "lag_14", "rolling_mean_7"]

def add_features(group: pd.DataFrame) -> pd.DataFrame:
    g = group.sort_values("date").copy()
    g["dayofweek"] = g["date"].dt.dayofweek
    g["month"] = g["date"].dt.month
    g["dayofyear"] = g["date"].dt.dayofyear
    g["lag_7"] = g["sales"].shift(7)
    g["lag_14"] = g["sales"].shift(14)
    g["rolling_mean_7"] = g["sales"].shift(1).rolling(7).mean()
    return g.dropna(subset=["lag_7", "lag_14", "rolling_mean_7"])

def metric_report(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    nonzero = y_true != 0
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape_percent": float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100) if nonzero.any() else None
    }

def train_forecaster(df: pd.DataFrame):
    """Train one pooled model with a chronological holdout."""
    prepared = []
    for _, group in df.groupby(["store_id", "item_id"]):
        feat = add_features(group)
        if len(feat) >= 10:
            prepared.append(feat)
    if not prepared:
        raise ValueError("Not enough history to train forecasting model.")
    data = pd.concat(prepared).sort_values("date")
    cutoff = data["date"].quantile(0.8)
    train = data[data.date <= cutoff]
    test = data[data.date > cutoff]
    if len(train) < 20 or len(test) < 5:
        raise ValueError("Insufficient train/test rows after chronological split.")
    model = RandomForestRegressor(n_estimators=180, max_depth=12, min_samples_leaf=2,
                                  random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], train["sales"])
    pred = np.maximum(model.predict(test[FEATURES]), 0)
    rf_metrics = metric_report(test["sales"], pred)

    # Same-weekday seasonal naive baseline: lag_7 feature.
    baseline_metrics = metric_report(test["sales"], test["lag_7"])
    model.fit(data[FEATURES], data["sales"])
    return model, {"random_forest": rf_metrics, "seasonal_naive": baseline_metrics,
                   "training_rows": int(len(data)), "test_rows": int(len(test)),
                   "validation_cutoff": str(cutoff.date())}

def forecast_item(model, history: pd.DataFrame, store_id: str, item_id: str, horizon=14):
    if horizon not in (7, 14, 30):
        raise ValueError("horizon must be 7, 14 or 30")
    hist = history[(history.store_id.astype(str) == str(store_id)) &
                   (history.item_id.astype(str) == str(item_id))].sort_values("date").copy()
    if len(hist) < 15:
        raise ValueError("At least 15 historical observations are required.")
    values = hist["sales"].astype(float).tolist()
    last_date = hist["date"].max()
    last_price = float(hist["price"].iloc[-1])
    last_promo = int(hist["promotion"].iloc[-1])
    rows = []
    for step in range(1, horizon + 1):
        date = last_date + pd.Timedelta(days=step)
        row = {
            "dayofweek": date.dayofweek, "month": date.month, "dayofyear": date.dayofyear,
            "promotion": last_promo, "price": last_price,
            "lag_7": values[-7], "lag_14": values[-14],
            "rolling_mean_7": float(np.mean(values[-7:]))
        }
        pred = max(0.0, float(model.predict(pd.DataFrame([row])[FEATURES])[0]))
        values.append(pred)
        rows.append({"date": date.date().isoformat(), "predicted_sales": round(pred, 2)})
    return rows
