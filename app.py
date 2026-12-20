"""RetailPulse Streamlit dashboard. Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st
from analysis import (clean, monthly_trend, category_summary, rfm,
                      segment_summary, cohort_repeat, insights)

st.set_page_config(page_title="RetailPulse", layout="wide")
st.title("🛒 RetailPulse — E-commerce Sales & Customer Segmentation")
st.caption("Sample data is synthetic (see generate_data.py). Upload a real orders export with the same columns to analyse it.")

uploaded = st.file_uploader("Upload orders CSV (optional)", type="csv")
raw = pd.read_csv(uploaded) if uploaded else pd.read_csv("data/sample_orders.csv")
df, report = clean(raw)
st.info(f"Cleaned {report['rows_in']} → {report['rows_out']} orders "
        f"({report['duplicates_removed']} duplicates, {report['return_rows_removed']} return rows removed, "
        f"{report['missing_city_filled']} missing cities filled).")

c1, c2 = st.columns(2)
cats = c1.multiselect("Category", sorted(df["category"].unique()), default=sorted(df["category"].unique()))
cities = c2.multiselect("City", sorted(df["city"].unique()), default=sorted(df["city"].unique()))
view = df[df["category"].isin(cats) & df["city"].isin(cities)]
r = rfm(view)

cols = st.columns(4)
cols[0].metric("Revenue", f"₹{view['revenue_inr'].sum():,.0f}")
cols[1].metric("Orders", len(view))
cols[2].metric("Customers", view["customer_id"].nunique())
cols[3].metric("Avg order value", f"₹{view['revenue_inr'].mean():,.0f}")

st.subheader("Monthly revenue trend")
st.line_chart(monthly_trend(view).set_index("order_date")[["revenue_inr"]])
left, right = st.columns(2)
left.subheader("Category performance"); left.dataframe(category_summary(view), use_container_width=True)
right.subheader("RFM segments"); right.dataframe(segment_summary(r), use_container_width=True)
st.subheader("Repeat-purchase cohorts")
st.dataframe(cohort_repeat(view), use_container_width=True)
st.subheader("Customer segments (downloadable)")
st.dataframe(r.sort_values("monetary_inr", ascending=False).head(50), use_container_width=True)
st.download_button("Download all customer segments CSV",
                   r.to_csv(index=False), "customer_segments.csv", "text/csv")
st.subheader("Insights")
for note in insights(view, r):
    st.write("•", note)
