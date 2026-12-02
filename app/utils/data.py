from pathlib import Path
import os
import pandas as pd

DEFAULT_DATA_PATH = Path(os.getenv("DATA_PATH", "data/sample/retail_sales.csv"))
REQUIRED_COLUMNS = {
    "date", "store_id", "item_id", "sales", "price",
    "promotion", "inventory_on_hand", "lead_time_days"
}

def load_sales_data(path=DEFAULT_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Run python scripts/generate_sample_data.py")
    df = pd.read_csv(path, parse_dates=["date"])
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.drop_duplicates().copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ["sales", "price", "inventory_on_hand", "lead_time_days"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "store_id", "item_id", "sales", "price"])
    df["sales"] = df["sales"].clip(lower=0)
    df["promotion"] = df["promotion"].astype(int).clip(0, 1)
    return df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
