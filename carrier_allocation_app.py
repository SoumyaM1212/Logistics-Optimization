'''
Project Name : Smart Carrier Allocation for Outbound Freight
Company      : Crevavi Technologies
Author       : Soumya Basappa Mattikoppa
Date          : 20-11-2026
Technologies : Python, Streamlit, Pandas, NumPy, CSV
Description  : Allocates outbound shipments to carriers using a cost model that combines freight cost with expected late-delivery cost, within each carrier's monthly capacity.import numpy as np
'''
import numpy as np
import pandas as pd
import streamlit as st
from data import CARRIERS, RATE, load_data, late_stats

st.set_page_config(page_title="Smart Carrier Allocation", page_icon="🚚", layout="wide")

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1250px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#0f2b46 0%,#1b4965 100%);}
[data-testid="stSidebar"] label p, [data-testid="stSidebar"] h3 {color: #eaf2f8 !important;}
.hero {background: linear-gradient(120deg,#0f2b46,#1b7f8c); padding: 28px 32px; border-radius: 16px; margin-bottom: 22px;}
.hero h1 {margin: 0; padding: 0; font-size: 2rem; color: #fff !important;}
.hero p {margin: 6px 0 0 0; color: #dbeef0; font-size: 1rem;}
.kpi-row {display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 22px;}
.kpi {background: #fff; border-radius: 14px; padding: 18px 20px; box-shadow: 0 2px 10px rgba(0,0,0,.10); border-top: 4px solid #1b7f8c;}
.kpi-label {color: #5f6b76; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em;}
.kpi-value {color: #0f2b46; font-size: 1.7rem; font-weight: 700; margin-top: 4px;}
.kpi-delta {font-size: .85rem; font-weight: 600; margin-top: 2px;}
.kpi-delta.good {color: #1e8e3e;}
.kpi-delta.bad {color: #d93025;}
.section {font-size: 1.2rem; font-weight: 700; margin: 28px 0 10px 0; padding-left: 10px; border-left: 5px solid #1b7f8c;}
.callout {background: #e8f6f3; border-left: 5px solid #1b7f8c; padding: 14px 18px; border-radius: 8px; color: #0f2b46; margin: 12px 0;}
.util-row {display: flex; align-items: center; gap: 12px; margin: 10px 0;}
.util-name {width: 90px; font-weight: 600;}
.util-bar {flex: 1; background: #d9e2ea; border-radius: 8px; height: 16px; overflow: hidden;}
.util-fill {height: 100%; border-radius: 8px; background: linear-gradient(90deg,#1b7f8c,#3fb8af);}
.util-pct {width: 55px; text-align: right; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


def kpi(label, value, delta=None, good=True):
    d = f'<div class="kpi-delta {"good" if good else "bad"}">{delta}</div>' if delta else ""
    return f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{d}</div>'


def kpi_row(items):
    st.markdown('<div class="kpi-row">' + "".join(items) + "</div>", unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="section">{text}</div>', unsafe_allow_html=True)


st.markdown('<div class="hero"><h1>🚚 Smart Carrier Allocation</h1>'
            '<p>Pick carriers by freight cost plus the expected cost of late delivery, '
            'while respecting each carrier\'s monthly capacity.</p></div>', unsafe_allow_html=True)

df = load_data().copy()

with st.sidebar:
    st.markdown("### Controls")
    penalty = st.number_input("Late penalty (₹ per day late)", 100, 5000, 600, 50)
    headroom = st.slider("Carrier capacity vs. its busiest month today (%)", 100, 200, 120, 5)
    smoothing = st.slider("Smoothing (pseudo-consignments)", 1, 100, 20)

# ---------------- Cost model ----------------
stats = late_stats(df, smoothing)
n, k = len(df), len(CARRIERS)

freight = np.zeros((n, k))
p_late = np.zeros((n, k))
avg_delay = np.zeros((n, k))
for j, c in enumerate(CARRIERS):
    keys = pd.MultiIndex.from_arrays([np.full(n, c), df["region"].to_numpy()])
    freight[:, j] = RATE[c] * df["weight_kg"].to_numpy() * df["distance_km"].to_numpy() / 100
    p_late[:, j] = stats["late_rate"].reindex(keys).to_numpy()
    avg_delay[:, j] = stats["avg_delay"].reindex(keys).to_numpy()
late_cost = p_late * avg_delay * penalty
total = freight + late_cost

# ---------------- Monthly capacity ----------------
month = df["ship_date"].dt.to_period("M").astype(str).to_numpy()
hist_monthly = pd.crosstab(df["carrier"], month).reindex(CARRIERS)
cap = np.ceil(hist_monthly.max(axis=1).to_numpy() * headroom / 100).astype(int)

# ---------------- Greedy allocation (largest regret first) ----------------
choice = np.full(n, -1)
for m in np.unique(month):
    idx = np.where(month == m)[0]
    left = cap.copy()
    srt = np.sort(total[idx], axis=1)
    regret = srt[:, 1] - srt[:, 0]
    for i in idx[np.argsort(-regret)]:
        for j in np.argsort(total[i]):
            if left[j] > 0:
                choice[i] = j
                left[j] -= 1
                break

rows = np.arange(n)
cur = df["carrier"].map({c: i for i, c in enumerate(CARRIERS)}).to_numpy()
df["model_carrier"] = np.array(CARRIERS)[choice]


def summ(sel):
    return {"freight": freight[rows, sel].sum(), "late": late_cost[rows, sel].sum(),
            "total": total[rows, sel].sum(), "late_rate": p_late[rows, sel].mean() * 100}


h, m_ = summ(cur), summ(choice)
saving = h["total"] - m_["total"]
d_freight = m_["freight"] - h["freight"]
d_rate = m_["late_rate"] - h["late_rate"]
moved = (choice != cur).mean() * 100

kpi_row([
    kpi("Expected cost: habit", f"₹{h['total']/1e5:,.1f} L"),
    kpi("Expected cost: model", f"₹{m_['total']/1e5:,.1f} L",
        f"{'▼' if saving >= 0 else '▲'} ₹{abs(saving)/1e5:,.1f} L ({abs(saving)/h['total']*100:.1f}%)", saving >= 0),
    kpi("Freight cost change", f"₹{d_freight/1e5:+,.1f} L",
        "model pays more freight" if d_freight > 0 else "model pays less freight", d_freight <= 0),
    kpi("Expected late rate", f"{m_['late_rate']:.1f}%", f"{d_rate:+.1f} pts vs habit", d_rate <= 0),
])

st.markdown(f'<div class="callout"><b>{moved:.0f}%</b> of consignments get a different carrier than today. '
            f'The model accepts slightly different freight spend to avoid late-delivery cost.</div>',
            unsafe_allow_html=True)

# ---------------- Carrier mix ----------------
section("Carrier share by region")
a, b = st.columns(2)
with a:
    st.markdown("**Habit (%)**")
    st.dataframe((pd.crosstab(df["region"], df["carrier"], normalize="index") * 100).round(0))
with b:
    st.markdown("**Cost model (%)**")
    st.dataframe((pd.crosstab(df["region"], df["model_carrier"], normalize="index") * 100).round(0))

# ---------------- Capacity utilisation ----------------
section("Capacity utilisation under the model (average month)")
util = pd.crosstab(df["model_carrier"], month).reindex(CARRIERS).fillna(0)
util_pct = util.div(cap, axis=0).mul(100).mean(axis=1)
bars = "".join(
    f'<div class="util-row"><div class="util-name">{c}</div>'
    f'<div class="util-bar"><div class="util-fill" style="width:{min(v, 100):.0f}%"></div></div>'
    f'<div class="util-pct">{v:.0f}%</div></div>'
    for c, v in util_pct.items())
st.markdown(bars, unsafe_allow_html=True)
st.bar_chart(util.T)

# ---------------- Model inputs ----------------
section("Carrier performance used by the model")
view = stats[["n", "late_rate", "avg_delay"]].copy()
view["late_rate"] = (view["late_rate"] * 100).round(1)
view["avg_delay"] = view["avg_delay"].round(2)
view.columns = ["Consignments", "Late rate (%)", "Avg delay when late (days)"]
st.dataframe(view)

st.download_button("⬇ Download allocation (CSV)",
                   df[["consignment_id", "ship_date", "region", "carrier", "model_carrier"]].to_csv(index=False),
                   "carrier_allocation.csv")

st.markdown('<div class="callout">Late rates are estimated from the same 90 days they are tested on, so treat the '
            'saving as an upper bound. Validate with a pilot on a few lanes first.</div>', unsafe_allow_html=True)