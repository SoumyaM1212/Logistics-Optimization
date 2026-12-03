import numpy as np
import pandas as pd
import streamlit as st

REGIONS = ["North", "South", "East", "West"]
CARRIERS = ["Carrier A", "Carrier B", "Carrier C", "Carrier D"]
WAREHOUSES = ["Belagavi", "Pune", "Hyderabad"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BAND_LABELS = ["<250 kg", "250-500 kg", "500-700 kg", ">700 kg"]

# Rs per kg per 100 km (Carrier C is the cheapest on paper)
RATE = {"Carrier A": 0.62, "Carrier B": 0.55, "Carrier C": 0.46, "Carrier D": 0.58}
BASE_KM = {"North": 1400, "South": 650, "East": 1700, "West": 500}

# "Carrier A always does the North" -> habit-based assignment probabilities (A, B, C, D)
HABIT = {
    "North": [0.70, 0.10, 0.10, 0.10],
    "South": [0.10, 0.10, 0.70, 0.10],
    "East":  [0.10, 0.60, 0.15, 0.15],
    "West":  [0.30, 0.10, 0.10, 0.50],
}


def make_data(n=20_000, seed=42):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-08-01")
    df = pd.DataFrame({
        "consignment_id": [f"CN{100000 + i}" for i in range(n)],
        "ship_date": start + pd.to_timedelta(rng.integers(0, 90, n), unit="D"),
        "warehouse": rng.choice(WAREHOUSES, n, p=[0.5, 0.3, 0.2]),
        "region": rng.choice(REGIONS, n, p=[0.2, 0.35, 0.2, 0.25]),
        "weight_kg": rng.gamma(3, 120, n).clip(20, 3000).round(0),
    })

    carrier = np.empty(n, dtype=object)
    for r, p in HABIT.items():
        m = (df["region"] == r).to_numpy()
        carrier[m] = rng.choice(CARRIERS, m.sum(), p=p)
    df["carrier"] = carrier

    df["distance_km"] = (df["region"].map(BASE_KM) * rng.uniform(0.8, 1.2, n)).round(0)
    df["promised_days"] = np.ceil(df["distance_km"] / 450).astype(int) + 1
    df["promise_date"] = df["ship_date"] + pd.to_timedelta(df["promised_days"], unit="D")
    df["ship_weekday"] = df["ship_date"].dt.day_name()
    df["weight_band"] = pd.cut(df["weight_kg"], [0, 250, 500, 700, 10_000],
                               labels=BAND_LABELS).astype(str)

    # Hidden root causes that the charts should reveal
    p_late = np.full(n, 0.075)
    p_late += ((df["carrier"] == "Carrier C") & (df["region"] == "South")).to_numpy() * 0.30
    p_late += df["ship_weekday"].isin(["Friday", "Saturday"]).to_numpy() * 0.12
    p_late += (df["weight_kg"] > 700).to_numpy() * 0.10
    p_late += (df["region"] == "East").to_numpy() * 0.04

    late = rng.random(n) < p_late
    df["delay_days"] = np.where(late, rng.integers(1, 6, n), 0)
    df["late"] = df["delay_days"] > 0
    df["actual_days"] = df["promised_days"] + df["delay_days"]
    df["delivery_date"] = df["ship_date"] + pd.to_timedelta(df["actual_days"], unit="D")
    df["freight_cost"] = df["carrier"].map(RATE) * df["weight_kg"] * df["distance_km"] / 100
    return df


load_data = st.cache_data(make_data)


def late_stats(df, smoothing=20):
    """Late rate and avg delay (when late) per carrier x region, smoothed toward the overall average."""
    overall = df["late"].mean()
    avg_delay_all = df.loc[df["late"], "delay_days"].mean()
    g = df.groupby(["carrier", "region"]).agg(
        n=("late", "size"), late_n=("late", "sum"), delay_sum=("delay_days", "sum"))
    g = g.reindex(pd.MultiIndex.from_product([CARRIERS, REGIONS], names=["carrier", "region"]))
    g = g.fillna(0)
    g["late_rate"] = (g["late_n"] + smoothing * overall) / (g["n"] + smoothing)
    g["avg_delay"] = (g["delay_sum"] + 5 * avg_delay_all) / (g["late_n"] + 5)
    return g