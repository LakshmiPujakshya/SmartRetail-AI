from app.utils.data import load_sales_data
from app.models.forecasting import add_features, metric_report
from app.models.stockout import build_stockout_labels

def test_sample_data_loads():
    df = load_sales_data()
    assert len(df) > 1000
    assert {"date", "sales", "store_id", "item_id"}.issubset(df.columns)

def test_feature_engineering_creates_lags():
    df = load_sales_data()
    group = df[(df.store_id == "S01") & (df.item_id == "P001")]
    featured = add_features(group)
    assert {"lag_7", "lag_14", "rolling_mean_7"}.issubset(featured.columns)
    assert len(featured) > 0

def test_metric_report():
    metrics = metric_report([10, 20], [12, 18])
    assert metrics["mae"] == 2
    assert metrics["rmse"] > 0

def test_stockout_labels_are_binary():
    df = load_sales_data().head(100)
    labelled = build_stockout_labels(df)
    assert set(labelled.stockout_risk.unique()).issubset({0, 1})
