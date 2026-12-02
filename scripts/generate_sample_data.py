from pathlib import Path
import numpy as np
import pandas as pd

def generate(path="data/sample/retail_sales.csv", seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    rows = []
    for store in range(1, 5):
        for item in range(1, 13):
            base = rng.uniform(8, 45)
            price = rng.uniform(5, 80)
            lead = int(rng.integers(2, 8))
            for date in dates:
                weekly = 1.0 + (0.18 if date.dayofweek in (4, 5) else 0.0)
                seasonal = 1.0 + 0.20 * np.sin(2 * np.pi * date.dayofyear / 365.25)
                promotion = int(rng.random() < 0.12)
                promo_effect = 1.35 if promotion else 1.0
                store_effect = 0.85 + store * 0.08
                item_effect = 0.75 + item * 0.035
                mean = base * weekly * seasonal * promo_effect * store_effect * item_effect
                sales = int(max(0, rng.poisson(mean)))
                inventory = max(0, int(mean * lead * rng.uniform(0.7, 2.2)))
                rows.append((date.date().isoformat(), f"S{store:02d}", f"P{item:03d}",
                             sales, round(price * (0.95 if promotion else 1.0), 2),
                             promotion, inventory, lead))
    df = pd.DataFrame(rows, columns=["date", "store_id", "item_id", "sales", "price",
                                     "promotion", "inventory_on_hand", "lead_time_days"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Wrote {len(df):,} synthetic rows to {path}")

if __name__ == "__main__":
    generate()
