'''
Project Name   :Self-Service Freight Planner Cockpit
Project Type   : Proof of Concept (POC)
Company        : Crevavi Technologies
Author         : Soumya Basappa Mattikoppa
Date           : 20-11-2026
Technologies   : Python, Streamlit, Pandas, NumPy, Matplotlib, CSV
Description    :  Lets freight planners spot at-risk shipments, decidewhat to expedite, and test carrier changes themselves without waiting for the analytics team.
'''
import numpy as np
import pandas as pd
import streamlit as st
from data import CARRIERS, RATE, REGIONS, WAREHOUSES, late_stats, load_data

st.set_page_config(page_title="Freight Planner Cockpit", page_icon="🧭", layout="wide")

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1300px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#24124d 0%,#42257f 100%);}
[data-testid="stSidebar"] label p, [data-testid="stSidebar"] h3 {color: #efe9fb !important;}
.hero {background: linear-gradient(120deg,#24124d,#6c3fc5); padding: 28px 32px; border-radius: 16px; margin-bottom: 22px;}
.hero h1 {margin: 0; padding: 0; font-size: 2rem; color: #fff !important;}
.hero p {margin: 6px 0 0 0; color: #e4dafa; font-size: 1rem;}
.kpi-row {display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 22px;}
.kpi {background: #fff; border-radius: 14px; padding: 18px 20px; box-shadow: 0 2px 10px rgba(0,0,0,.10); border-top: 4px solid #6c3fc5;}
.kpi-label {color: #655b7a; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em;}
.kpi-value {color: #24124d; font-size: 1.7rem; font-weight: 700; margin-top: 4px;}
.kpi-delta {font-size: .85rem; font-weight: 600; margin-top: 2px;}
.kpi-delta.good {color: #1e8e3e;}
.kpi-delta.bad {color: #d93025;}
.section {font-size: 1.2rem; font-weight: 700; margin: 24px 0 10px 0; padding-left: 10px; border-left: 5px solid #6c3fc5;}
table.rt {width: 100%; border-collapse: collapse; background: #fff; border-radius: 12px; overflow: hidden;
          box-shadow: 0 2px 10px rgba(0,0,0,.10); color: #24124d; font-size: .92rem;}
table.rt th {background: #42257f; color: #fff; text-align: left; padding: 10px 12px; font-weight: 600;}
table.rt td {padding: 9px 12px; border-bottom: 1px solid #ece8f5;}
table.rt tr:hover td {background: #f6f2ff;}
.pill {padding: 3px 10px; border-radius: 12px; font-weight: 700; font-size: .85rem;}
.pill.high {background: #fde2e0; color: #b3261e;}
.pill.med {background: #fff1d6; color: #9a6200;}
.pill.low {background: #e2f5e6; color: #1e7a34;}
.note {background: #f1ebfd; border-left: 5px solid #6c3fc5; padding: 12px 16px; border-radius: 8px; color: #24124d; margin: 10px 0;}
</style>
""", unsafe_allow_html=True)


def kpi(label, value, delta=None, good=True):
    d = f'<div class="kpi-delta {"good" if good else "bad"}">{delta}</div>' if delta else ""
    return f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{d}</div>'


def kpi_row(items):
    st.markdown('<div class="kpi-row">' + "".join(items) + "</div>", unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="section">{text}</div>', unsafe_allow_html=True)


def risk_pill(r):
    cls = "high" if r >= 0.6 else "med" if r >= 0.4 else "low"
    return f'<span class="pill {cls}">{r * 100:.0f}%</span>'


def at_risk_table(d):
    head = ("<tr><th>Consignment</th><th>Carrier</th><th>Region</th><th>Promise date</th>"
            "<th>Days left</th><th>Late risk</th><th>Expected cost</th></tr>")
    body = "".join(
        f"<tr><td>{r.consignment_id}</td><td>{r.carrier}</td><td>{r.region}</td>"
        f"<td>{r.promise_date:%d %b}</td>"
        f"<td>{'OVERDUE' if r.days_to_promise < 0 else r.days_to_promise}</td>"
        f"<td>{risk_pill(r.risk)}</td><td>₹{r.exp_cost:,.0f}</td></tr>"
        for r in d.itertuples())
    return f'<table class="rt">{head}{body}</table>'


st.markdown('<div class="hero"><h1>🧭 Freight Planner Cockpit</h1>'
            '<p>See at-risk shipments before they miss the promise date, decide what to expedite, '
            'and test carrier changes yourself.</p></div>', unsafe_allow_html=True)

df = load_data().copy()

# ---------------- Sidebar controls ----------------
with st.sidebar:
    st.markdown("### Controls")
    max_d = df["ship_date"].max().date()
    min_d = df["ship_date"].min().date()
    asof = pd.Timestamp(st.date_input("As-of date", value=max_d,
                                      min_value=min_d + pd.Timedelta(days=14), max_value=max_d))
    penalty = st.number_input("Late penalty (₹ per day late)", 100, 5000, 600, 50)
    threshold = st.slider("At-risk threshold (late probability %)", 10, 90, 40) / 100
    f_region = st.multiselect("Region", REGIONS, default=REGIONS)
    f_carrier = st.multiselect("Carrier", CARRIERS, default=CARRIERS)
    f_wh = st.multiselect("Warehouse", WAREHOUSES, default=WAREHOUSES)

# ---------------- History (delivered) vs. open shipments ----------------
# In production, "open" comes from your TMS (shipped, not yet delivered).
hist = df[df["delivery_date"] <= asof]
open_ = df[(df["ship_date"] <= asof) & (df["delivery_date"] > asof)].copy()

base = hist["late"].mean()
avg_delay = hist.loc[hist["late"], "delay_days"].mean()


def lifts(h, cols, k=20):
    g = h.groupby(cols)["late"].agg(["sum", "count"])
    return ((g["sum"] + k * base) / (g["count"] + k)) / base


l_cr = (lifts(hist, ["carrier", "region"])
        .reindex(pd.MultiIndex.from_arrays([open_["carrier"], open_["region"]]))
        .fillna(1).to_numpy())
l_wd = open_["ship_weekday"].map(lifts(hist, "ship_weekday")).fillna(1).to_numpy()
l_wb = open_["weight_band"].map(lifts(hist, "weight_band")).fillna(1).to_numpy()

# Simple, explainable risk score: base late rate x lift of each factor
open_["risk"] = np.clip(base * l_cr * l_wd * l_wb, 0, 0.95)
open_["days_to_promise"] = (open_["promise_date"] - asof).dt.days
open_.loc[open_["days_to_promise"] < 0, "risk"] = 1.0
open_["exp_cost"] = open_["risk"] * avg_delay * penalty

view = open_[open_["region"].isin(f_region) & open_["carrier"].isin(f_carrier)
             & open_["warehouse"].isin(f_wh)]

kpi_row([
    kpi("In transit", f"{len(view):,}"),
    kpi("At risk", f"{(view['risk'] >= threshold).sum():,}", f"risk ≥ {threshold * 100:.0f}%", False),
    kpi("Already past promise date", f"{(view['days_to_promise'] < 0).sum():,}", None),
    kpi("Expected late cost", f"₹{view['exp_cost'].sum():,.0f}"),
])

tab1, tab2, tab3 = st.tabs(["⚠ At-risk shipments", "⚡ Expedite planner", "🔁 Carrier what-if"])

# ---------------- Tab 1: at-risk list ----------------
with tab1:
    at_risk = view[view["risk"] >= threshold].sort_values("exp_cost", ascending=False)
    section("Top 12 at-risk shipments by expected cost")
    if at_risk.empty:
        st.info("No shipments above the threshold for the current filters.")
    else:
        st.markdown(at_risk_table(at_risk.head(12)), unsafe_allow_html=True)
        section("At-risk shipments by region and carrier")
        st.bar_chart(at_risk.groupby(["region", "carrier"]).size().unstack(fill_value=0))
        with st.expander("See the full at-risk list"):
            st.dataframe(
                at_risk[["consignment_id", "carrier", "region", "warehouse", "ship_date", "promise_date",
                         "days_to_promise", "weight_kg", "risk", "exp_cost"]],
                column_config={
                    "risk": st.column_config.ProgressColumn("Late risk", min_value=0, max_value=1, format="%.0f%%"),
                    "exp_cost": st.column_config.NumberColumn("Expected cost (₹)", format="%.0f"),
                },
                hide_index=True)
    st.markdown('<div class="note">Risk = overall late rate × lift from carrier-region, dispatch weekday and weight '
                'band, learned only from shipments already delivered by the as-of date.</div>',
                unsafe_allow_html=True)

# ---------------- Tab 2: expedite planner ----------------
with tab2:
    a, b, c = st.columns(3)
    exp_cost = a.number_input("Expedite cost per consignment (₹)", 0, 20000, 800, 100)
    eff = b.slider("Chance expedite removes the delay (%)", 10, 100, 70) / 100
    budget = c.number_input("Expedite budget (₹)", 0, 1_000_000, 50_000, 5_000)

    cand = view.copy()
    cand["saving"] = cand["exp_cost"] * eff
    cand["net_benefit"] = cand["saving"] - exp_cost
    cand = cand[cand["net_benefit"] > 0].sort_values("net_benefit", ascending=False)
    cand["Expedite?"] = (exp_cost * np.arange(1, len(cand) + 1)) <= budget

    if cand.empty:
        st.info("No shipment is worth expediting at these settings.")
    else:
        section("Suggested expedite list (tick or untick to override)")
        edited = st.data_editor(
            cand[["Expedite?", "consignment_id", "carrier", "region", "days_to_promise",
                  "risk", "saving", "net_benefit"]],
            column_config={
                "risk": st.column_config.ProgressColumn("Late risk", min_value=0, max_value=1, format="%.0f%%"),
                "saving": st.column_config.NumberColumn("Expected saving (₹)", format="%.0f"),
                "net_benefit": st.column_config.NumberColumn("Net benefit (₹)", format="%.0f"),
            },
            disabled=["consignment_id", "carrier", "region", "days_to_promise", "risk", "saving", "net_benefit"],
            hide_index=True,
            key=f"edit_{asof}_{exp_cost}_{eff}_{budget}_{penalty}_{len(cand)}")
        chosen = edited[edited["Expedite?"]]
        spend = len(chosen) * exp_cost
        net = chosen["saving"].sum() - spend
        kpi_row([
            kpi("Shipments to expedite", f"{len(chosen):,}"),
            kpi("Spend", f"₹{spend:,.0f}", f"budget ₹{budget:,.0f}", spend <= budget),
            kpi("Net expected benefit", f"₹{net:,.0f}", "saving minus spend", net >= 0),
        ])
        st.download_button("⬇ Download expedite list (CSV)", chosen.to_csv(index=False), "expedite_list.csv")

# ---------------- Tab 3: carrier what-if ----------------
with tab3:
    stats = late_stats(hist, 20)
    a, b, c, d = st.columns(4)
    region = a.selectbox("Region", REGIONS)
    frm = b.selectbox("Move from", CARRIERS, index=2)
    to = c.selectbox("Move to", [x for x in CARRIERS if x != frm])
    shift = d.slider("% of volume moved", 0, 100, 100) / 100

    recent = df[(df["ship_date"] > asof - pd.Timedelta(days=30)) & (df["ship_date"] <= asof)
                & (df["region"] == region) & (df["carrier"] == frm)]
    if recent.empty:
        st.warning("No shipments for this carrier and region in the last 30 days.")
    else:
        def cost_for(carrier):
            fr = (RATE[carrier] * recent["weight_kg"] * recent["distance_km"] / 100).sum()
            p = stats.loc[(carrier, region), "late_rate"]
            dl = stats.loc[(carrier, region), "avg_delay"]
            return fr, p * dl * penalty * len(recent), p * 100

        f0, l0, p0 = cost_for(frm)
        f1, l1, p1 = cost_for(to)
        new_f = (1 - shift) * f0 + shift * f1
        new_l = (1 - shift) * l0 + shift * l1
        new_p = (1 - shift) * p0 + shift * p1

        st.markdown(f'<div class="note">Based on <b>{len(recent)}</b> shipments on {frm} to {region} '
                    f'in the last 30 days.</div>', unsafe_allow_html=True)
        kpi_row([
            kpi("Freight cost", f"₹{new_f:,.0f}", f"{new_f - f0:+,.0f}", new_f <= f0),
            kpi("Expected late cost", f"₹{new_l:,.0f}", f"{new_l - l0:+,.0f}", new_l <= l0),
            kpi("Total", f"₹{new_f + new_l:,.0f}", f"{(new_f + new_l) - (f0 + l0):+,.0f}", (new_f + new_l) <= (f0 + l0)),
            kpi("Expected late rate", f"{new_p:.1f}%", f"{new_p - p0:+.1f} pts", new_p <= p0),
        ])
        st.markdown('<div class="note">Check that the receiving carrier has spare monthly capacity. '
                    'The Carrier Allocation app handles that.</div>', unsafe_allow_html=True)