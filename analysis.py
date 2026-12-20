"""RetailPulse core analysis: cleaning, revenue trends, RFM segmentation, cohorts.

CLI:  python analysis.py
Segmentation is rule-based (RFM quintile scores + named rules) - no ML model,
which makes every segment explainable to a business stakeholder.
"""
import os

import numpy as np
import pandas as pd


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {"rows_in": len(df)}
    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])
    before = len(df)
    df = df.drop_duplicates(subset="order_id")
    report["duplicates_removed"] = before - len(df)
    returns = df["quantity"] < 0
    report["return_rows_removed"] = int(returns.sum())
    df = df[~returns]  # analyse completed sales; returns deserve their own report
    report["missing_city_filled"] = int(df["city"].isna().sum())
    df["city"] = df["city"].fillna("Unknown")
    report["rows_out"] = len(df)
    return df.sort_values("order_date").reset_index(drop=True), report


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    m = df.set_index("order_date").resample("M").agg(
        orders=("order_id", "count"), revenue_inr=("revenue_inr", "sum"),
        customers=("customer_id", "nunique"))
    m["avg_order_value"] = (m["revenue_inr"] / m["orders"]).round(0)
    m["revenue_mom_pct"] = (100 * m["revenue_inr"].pct_change()).round(1)
    return m.reset_index()


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("category").agg(orders=("order_id", "count"),
                                   revenue_inr=("revenue_inr", "sum"),
                                   avg_order_value=("revenue_inr", "mean")).round(0)
    g["revenue_share_pct"] = (100 * g["revenue_inr"] / g["revenue_inr"].sum()).round(1)
    return g.sort_values("revenue_inr", ascending=False).reset_index()


def rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Recency (days since last order), Frequency (orders), Monetary (spend),
    each scored 1-5 by quintile, then mapped to a named segment by rules."""
    snapshot = df["order_date"].max() + pd.Timedelta(days=1)
    r = df.groupby("customer_id").agg(
        recency_days=("order_date", lambda s: (snapshot - s.max()).days),
        frequency=("order_id", "count"),
        monetary_inr=("revenue_inr", "sum"),
        first_order=("order_date", "min"),
        last_order=("order_date", "max"),
    ).reset_index()
    # Quintile scores: 5 = best. rank(method='first') avoids duplicate-edge errors.
    r["r_score"] = pd.qcut(r["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    r["f_score"] = pd.qcut(r["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    r["m_score"] = pd.qcut(r["monetary_inr"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    r["segment"] = r.apply(_segment, axis=1)
    return r


def _segment(row) -> str:
    """Plain-English rules on (R, F) scores - easy to explain and audit."""
    R, F = row.r_score, row.f_score
    if R >= 4 and F >= 4:
        return "Champions"
    if F >= 4 and R >= 3:
        return "Loyal Customers"
    if R >= 4 and F <= 2:
        return "New / Promising"
    if R == 3 and F >= 3:
        return "Needs Attention"
    if R <= 2 and F >= 4:
        return "At Risk (were loyal)"
    if R <= 2 and F <= 2:
        return "Hibernating"
    return "Regulars"


def segment_summary(rfm_df: pd.DataFrame) -> pd.DataFrame:
    g = rfm_df.groupby("segment").agg(
        customers=("customer_id", "count"),
        avg_recency_days=("recency_days", "mean"),
        avg_orders=("frequency", "mean"),
        avg_spend_inr=("monetary_inr", "mean"),
        total_revenue_inr=("monetary_inr", "sum")).round(1)
    g["customer_share_pct"] = (100 * g["customers"] / g["customers"].sum()).round(1)
    g["revenue_share_pct"] = (100 * g["total_revenue_inr"] / g["total_revenue_inr"].sum()).round(1)
    return g.sort_values("total_revenue_inr", ascending=False).reset_index()


def cohort_repeat(df: pd.DataFrame) -> pd.DataFrame:
    """By first-order month: how many customers ever bought again, and how fast."""
    first = df.groupby("customer_id")["order_date"].min().rename("first_date")
    d = df.join(first, on="customer_id")
    d["cohort"] = d["first_date"].dt.to_period("M").dt.to_timestamp()
    rows = []
    for cohort, g in d.groupby("cohort"):
        cust_orders = g.groupby("customer_id").size()
        repeat = cust_orders[cust_orders > 1]
        second = (g[g["order_date"] > g["first_date"]].groupby("customer_id")["order_date"].min()
                  - g.groupby("customer_id")["first_date"].first())
        rows.append({
            "cohort_month": cohort,
            "new_customers": int(cust_orders.shape[0]),
            "repeat_customers": int(len(repeat)),
            "repeat_rate_pct": round(100 * len(repeat) / cust_orders.shape[0], 1),
            "median_days_to_2nd_order": int(second.dt.days.median()) if len(second) else np.nan,
        })
    return pd.DataFrame(rows)


def insights(df: pd.DataFrame, rfm_df: pd.DataFrame) -> list[str]:
    notes = []
    seg = segment_summary(rfm_df)
    champ = seg[seg["segment"] == "Champions"]
    if len(champ):
        c = champ.iloc[0]
        notes.append(f"Champions are {c['customer_share_pct']}% of customers but "
                     f"{c['revenue_share_pct']}% of revenue - protect them first.")
    risk = seg[seg["segment"] == "At Risk (were loyal)"]
    if len(risk):
        r = risk.iloc[0]
        notes.append(f"{int(r['customers'])} formerly-loyal customers are At Risk "
                     f"(avg {r['avg_orders']} orders, last bought {r['avg_recency_days']:.0f} days ago) - win-back campaign target.")
    cat = category_summary(df).iloc[0]
    notes.append(f"{cat['category']} drives the most revenue ({cat['revenue_share_pct']}% share, "
                 f"avg order ₹{cat['avg_order_value']:.0f}).")
    cohorts = cohort_repeat(df)
    mature = cohorts.iloc[:-2]  # last cohorts have not had time to repeat
    notes.append(f"Repeat-purchase rate averages {mature['repeat_rate_pct'].mean():.0f}% across mature cohorts; "
                 f"median time to second order is {mature['median_days_to_2nd_order'].median():.0f} days.")
    repeat_rev = rfm_df[rfm_df["frequency"] > 1]["monetary_inr"].sum()
    notes.append(f"Repeat customers generate {100 * repeat_rev / rfm_df['monetary_inr'].sum():.0f}% of all revenue.")
    return notes


def make_charts(df: pd.DataFrame, rfm_df: pd.DataFrame, outdir: str = "outputs") -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    paths = []
    m = monthly_trend(df)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(m["order_date"].dt.strftime("%Y-%m"), m["revenue_inr"] / 1e5)
    ax.set_ylabel("Revenue (₹ lakh)"); ax.set_title("Monthly revenue")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right"); fig.tight_layout()
    p = f"{outdir}/monthly_revenue.png"; fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)

    seg = segment_summary(rfm_df)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh(seg["segment"], seg["revenue_share_pct"])
    ax.set_xlabel("Revenue share %"); ax.set_title("Revenue share by RFM segment"); fig.tight_layout()
    p = f"{outdir}/segment_revenue_share.png"; fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, g in rfm_df.groupby("segment"):
        ax.scatter(g["recency_days"], g["frequency"], s=14, alpha=0.55, label=name)
    ax.set_xlabel("Recency (days since last order)"); ax.set_ylabel("Frequency (orders)")
    ax.set_title("Customers by recency vs frequency"); ax.legend(fontsize=8); fig.tight_layout()
    p = f"{outdir}/rfm_scatter.png"; fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)

    coh = cohort_repeat(df)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(coh["cohort_month"].dt.strftime("%Y-%m"), coh["repeat_rate_pct"], marker="o")
    ax.set_ylabel("Repeat rate %"); ax.set_title("Repeat-purchase rate by first-order cohort")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right"); fig.tight_layout()
    p = f"{outdir}/cohort_repeat.png"; fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)
    return paths


if __name__ == "__main__":
    raw = pd.read_csv("data/sample_orders.csv")
    df, report = clean(raw)
    print("Cleaning report:", report)
    print(f"Revenue: ₹{df['revenue_inr'].sum():,.0f} from {len(df)} orders, "
          f"{df['customer_id'].nunique()} customers, AOV ₹{df['revenue_inr'].mean():,.0f}")
    print("\nMonthly trend:\n", monthly_trend(df).to_string(index=False))
    print("\nCategories:\n", category_summary(df).to_string(index=False))
    r = rfm(df)
    print("\nRFM segments:\n", segment_summary(r).to_string(index=False))
    print("\nCohorts:\n", cohort_repeat(df).to_string(index=False))
    print("\nInsights:")
    for n in insights(df, r):
        print(" -", n)
    print("\nCharts:", make_charts(df, r))
    r.to_csv("outputs/customer_segments.csv", index=False)
    print("Saved outputs/customer_segments.csv")
