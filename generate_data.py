"""Generate clearly-labelled SYNTHETIC e-commerce orders data.

Sample data for learning/demo only. Customers have different buying
personalities (frequent high-spenders, occasional buyers, one-timers,
lapsed buyers) so RFM segmentation finds real structure. A few duplicates,
missing cities and negative-quantity returns rows are injected for cleaning.
"""
import numpy as np
import pandas as pd

PRODUCTS = {
    # category: (price range INR, share)
    "Electronics": ((1499, 24999), 0.22),
    "Fashion": ((499, 3999), 0.30),
    "Home & Kitchen": ((299, 5999), 0.20),
    "Beauty": ((199, 1999), 0.16),
    "Sports": ((399, 4999), 0.12),
}
CITIES = ["Chennai", "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Kochi", "Coimbatore"]
# segment personality: (share of customers, orders/year mean, spend multiplier, active window)
PERSONAS = {
    "champion": (0.10, 16, 1.8, (0, 365)),
    "loyal": (0.25, 7, 1.1, (0, 365)),
    "occasional": (0.35, 2.5, 0.8, (0, 365)),
    "one_timer": (0.20, 1, 0.9, (0, 365)),
    "lapsed": (0.10, 5, 1.0, (0, 150)),   # bought early in the year, then stopped
}


def generate(seed: int = 42, n_customers: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cats = list(PRODUCTS)
    cat_p = np.array([PRODUCTS[c][1] for c in cats]); cat_p /= cat_p.sum()
    personas = list(PERSONAS)
    persona_p = np.array([PERSONAS[p][0] for p in personas]); persona_p /= persona_p.sum()
    start = pd.Timestamp("2026-01-01")
    rows, order_id = [], 500001
    for cust in range(1, n_customers + 1):
        persona = rng.choice(personas, p=persona_p)
        _, orders_mean, spend_mult, (win_lo, win_hi) = PERSONAS[persona]
        n_orders = max(1, int(rng.poisson(orders_mean)))
        city = rng.choice(CITIES)
        for _ in range(n_orders):
            cat = rng.choice(cats, p=cat_p)
            lo, hi = PRODUCTS[cat][0]
            price = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) * spend_mult
            qty = int(rng.choice([1, 1, 1, 2, 3]))
            discount = float(rng.choice([0, 0, 5, 10, 15, 25]))
            day = start + pd.Timedelta(days=int(rng.integers(win_lo, win_hi)),
                                       hours=int(rng.integers(0, 24)))
            rows.append({
                "order_id": f"ORD-{order_id}",
                "order_date": day,
                "customer_id": f"CUST-{cust:04d}",
                "city": city,
                "category": cat,
                "quantity": qty,
                "unit_price_inr": round(price, 2),
                "discount_pct": discount,
                "channel": rng.choice(["App", "Website"], p=[0.68, 0.32]),
            })
            order_id += 1
    df = pd.DataFrame(rows)
    df["revenue_inr"] = (df["quantity"] * df["unit_price_inr"] * (1 - df["discount_pct"] / 100)).round(2)
    # Data-quality problems:
    idx = rng.choice(df.index, size=40, replace=False)
    df.loc[idx, "city"] = np.nan                                  # missing city
    idx = rng.choice(df.index, size=25, replace=False)
    df.loc[idx, "quantity"] = -1                                  # returns logged as negative qty
    df.loc[idx, "revenue_inr"] = -df.loc[idx, "revenue_inr"]
    df = pd.concat([df, df.sample(35, random_state=seed)], ignore_index=True)  # duplicates
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/sample_orders.csv", index=False)
    print(f"Wrote data/sample_orders.csv: {len(df)} rows (SYNTHETIC sample data), "
          f"{df['customer_id'].nunique()} customers, {df['order_date'].min()} to {df['order_date'].max()}")
