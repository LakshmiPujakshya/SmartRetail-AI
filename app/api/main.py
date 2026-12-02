from pathlib import Path
from fastapi import FastAPI, HTTPException
from app.utils.data import load_sales_data
from app.services.inventory import inventory_recommendation
from app.models.forecasting import train_forecaster, forecast_item
from app.models.stockout import train_stockout_model

app = FastAPI(title="SmartRetail AI API", version="1.0.0",
              description="Retail demand forecasting and inventory analytics API")

DATA_PATH = Path("data/sample/retail_sales.csv")
_model_cache = {}

def get_data():
    try:
        return load_sales_data(DATA_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

def get_models(df):
    if not _model_cache:
        try:
            forecast_model, forecast_metrics = train_forecaster(df)
            risk_model, risk_metrics = train_stockout_model(df)
            _model_cache.update(forecast=forecast_model, risk=risk_model,
                                forecast_metrics=forecast_metrics, risk_metrics=risk_metrics)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Model training failed: {exc}")
    return _model_cache

@app.get("/health")
def health():
    return {"status": "ok", "service": "SmartRetail AI"}

@app.get("/products")
def products():
    df = get_data()
    return df[["store_id", "item_id"]].drop_duplicates().astype(str).to_dict("records")

@app.get("/sales/summary")
def sales_summary():
    df = get_data()
    return {"rows": len(df), "total_sales_units": float(df.sales.sum()),
            "average_daily_sales": float(df.sales.mean()),
            "stores": int(df.store_id.nunique()), "products": int(df.item_id.nunique())}

@app.get("/forecast/{store_id}/{item_id}")
def demand_forecast(store_id: str, item_id: str, horizon: int = 14):
    df = get_data()
    models = get_models(df)
    try:
        forecast = forecast_item(models["forecast"], df, store_id, item_id, horizon)
        return {"store_id": store_id, "item_id": item_id, "horizon": horizon, "forecast": forecast}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.get("/stockout-risk/{store_id}/{item_id}")
def stockout_risk(store_id: str, item_id: str):
    df = get_data()
    row = df[(df.store_id.astype(str) == store_id) & (df.item_id.astype(str) == item_id)].sort_values("date").tail(1)
    if row.empty:
        raise HTTPException(status_code=404, detail="Store/product combination not found")
    models = get_models(df)
    features = row[["sales", "price", "promotion", "lead_time_days"]]
    probability = float(models["risk"].predict_proba(features)[0, 1])
    return {"store_id": store_id, "item_id": item_id, "stockout_risk_probability": round(probability, 4),
            "risk_level": "HIGH" if probability >= 0.65 else ("MEDIUM" if probability >= 0.35 else "LOW"),
            "label_caveat": "Model is trained on a rule-derived proxy label."}

@app.get("/inventory/{store_id}/{item_id}")
def inventory(store_id: str, item_id: str):
    df = get_data()
    rows = df[(df.store_id.astype(str) == store_id) & (df.item_id.astype(str) == item_id)].sort_values("date")
    if rows.empty:
        raise HTTPException(status_code=404, detail="Store/product combination not found")
    recent = rows.tail(28)
    last = rows.iloc[-1]
    return inventory_recommendation(recent.sales.mean(), last.inventory_on_hand,
                                    int(last.lead_time_days))
