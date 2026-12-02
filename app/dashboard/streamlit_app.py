import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px
from app.utils.data import load_sales_data
from app.services.inventory import inventory_recommendation
from app.models.forecasting import train_forecaster, forecast_item
from app.models.stockout import build_stockout_labels

st.set_page_config(page_title="SmartRetail AI", page_icon="📊", layout="wide")
st.title("📊 SmartRetail AI")
st.caption("Retail demand forecasting • Stockout risk • Inventory optimization")
st.info("Demonstration app: the bundled dataset is synthetic. Do not use its outputs for real purchasing decisions.")

@st.cache_data
def get_data():
    return load_sales_data(ROOT / "data/sample/retail_sales.csv")

try:
    df = get_data()
except Exception as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()

with st.sidebar:
    st.header("Filters")
    stores = ["All"] + sorted(df.store_id.astype(str).unique().tolist())
    store = st.selectbox("Store", stores)
    items = ["All"] + sorted(df.item_id.astype(str).unique().tolist())
    item = st.selectbox("Product", items)
    start, end = st.date_input("Date range", [df.date.min().date(), df.date.max().date()])

filtered = df.copy()
if store != "All":
    filtered = filtered[filtered.store_id.astype(str) == store]
if item != "All":
    filtered = filtered[filtered.item_id.astype(str) == item]
filtered = filtered[(filtered.date.dt.date >= start) & (filtered.date.dt.date <= end)]
if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Units sold", f"{filtered.sales.sum():,.0f}")
c2.metric("Average daily units", f"{filtered.sales.mean():.1f}")
c3.metric("Revenue proxy", f"{(filtered.sales * filtered.price).sum():,.0f}")
c4.metric("Stores / products", f"{filtered.store_id.nunique()} / {filtered.item_id.nunique()}")

tab1, tab2, tab3, tab4 = st.tabs(["Sales analytics", "Demand forecast", "Inventory", "Model insights"])
with tab1:
    daily = filtered.groupby("date", as_index=False).sales.sum()
    st.plotly_chart(px.line(daily, x="date", y="sales", title="Daily sales trend"), use_container_width=True)
    col_a, col_b = st.columns(2)
    with col_a:
        by_item = filtered.groupby("item_id", as_index=False).sales.sum().sort_values("sales", ascending=False)
        st.plotly_chart(px.bar(by_item, x="item_id", y="sales", title="Sales by product"), use_container_width=True)
    with col_b:
        by_store = filtered.groupby("store_id", as_index=False).sales.sum()
        st.plotly_chart(px.bar(by_store, x="store_id", y="sales", title="Sales by store"), use_container_width=True)
    promo = filtered.groupby("promotion", as_index=False).sales.mean()
    st.write("Average units sold by promotion status")
    st.dataframe(promo.rename(columns={"promotion":"Promotion (0/1)", "sales":"Average units"}), use_container_width=True)

with tab2:
    st.subheader("Demand forecasting")
    if store == "All" or item == "All":
        st.caption("Select one store and one product in the sidebar to generate a forecast.")
    else:
        horizon = st.selectbox("Forecast horizon", [7, 14, 30], index=1)
        if st.button("Generate forecast"):
            with st.spinner("Training demonstration model and generating forecast..."):
                model, metrics = train_forecaster(df)
                result = pd.DataFrame(forecast_item(model, df, store, item, horizon))
            st.dataframe(result, use_container_width=True)
            st.plotly_chart(px.line(result, x="date", y="predicted_sales", title="Predicted daily demand"), use_container_width=True)
            st.json(metrics)

with tab3:
    st.subheader("Inventory recommendations")
    latest = filtered.sort_values("date").groupby(["store_id", "item_id"], as_index=False).tail(1)
    recs = []
    for _, row in latest.iterrows():
        hist = filtered[(filtered.store_id == row.store_id) & (filtered.item_id == row.item_id)].tail(28)
        rec = inventory_recommendation(hist.sales.mean(), row.inventory_on_hand, int(row.lead_time_days))
        recs.append({"store_id": row.store_id, "item_id": row.item_id, **rec})
    rec_df = pd.DataFrame(recs)
    st.dataframe(rec_df, use_container_width=True)
    st.download_button("Download inventory recommendations", rec_df.to_csv(index=False), "inventory_recommendations.csv", "text/csv")

with tab4:
    st.subheader("Exploratory insights")
    labelled = build_stockout_labels(filtered)
    risk_rate = labelled.stockout_risk.mean() * 100
    st.metric("Rows flagged by rule-derived stockout proxy", f"{risk_rate:.1f}%")
    st.caption("This is a heuristic label based on stock versus estimated lead-time demand, not observed future stockout outcomes.")
    st.write("Top products by total units sold")
    st.dataframe(filtered.groupby("item_id").sales.sum().sort_values(ascending=False).head(10).reset_index(), use_container_width=True)
    st.write("Monthly sales")
    monthly = filtered.assign(month=filtered.date.dt.to_period("M").astype(str)).groupby("month", as_index=False).sales.sum()
    st.plotly_chart(px.bar(monthly, x="month", y="sales", title="Monthly sales"), use_container_width=True)

st.divider()
st.caption("Portfolio project • Synthetic demo dataset • Verify all results before using in a resume.")
