import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["sales", "price", "promotion", "lead_time_days"]

def build_stockout_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Rule-derived proxy label; not observed future stockout ground truth."""
    out = df.copy()
    demand = out.groupby(["store_id", "item_id"])["sales"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    safety_stock = 0.5 * demand * np.sqrt(out["lead_time_days"].clip(lower=1))
    out["stockout_risk"] = (
        out["inventory_on_hand"] < demand * out["lead_time_days"] + safety_stock
    ).astype(int)
    return out

def train_stockout_model(df: pd.DataFrame):
    labelled = build_stockout_labels(df).dropna(subset=FEATURES + ["stockout_risk"])
    X, y = labelled[FEATURES], labelled["stockout_risk"]
    if y.nunique() < 2 or len(y) < 30:
        raise ValueError("Need at least 30 rows and both classes for stockout model.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, (probs >= 0.5).astype(int), output_dict=True, zero_division=0)
    auc = float(roc_auc_score(y_test, probs)) if y_test.nunique() == 2 else None
    model.fit(X, y)
    return model, {"classification_report": report, "roc_auc": auc,
                   "rows": int(len(labelled)), "label_type": "rule-derived proxy"}
