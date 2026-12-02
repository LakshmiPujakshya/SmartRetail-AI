from pathlib import Path
import json
import joblib
from app.utils.data import load_sales_data
from app.models.forecasting import train_forecaster
from app.models.stockout import train_stockout_model

def main():
    df = load_sales_data()
    forecast_model, forecast_metrics = train_forecaster(df)
    stockout_model, stockout_metrics = train_stockout_model(df)
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    joblib.dump(forecast_model, out / "demand_forecaster.joblib")
    joblib.dump(stockout_model, out / "stockout_classifier.joblib")
    metrics = {"forecasting": forecast_metrics, "stockout": stockout_metrics}
    (out / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model artifacts to {out.resolve()}")

if __name__ == "__main__":
    main()
