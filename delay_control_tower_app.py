'''
Project Name   : Delivery Delay Control Tower
Project Type   : Proof of Concept (POC)
Company        : Crevavi Technologies
Author         : Soumya Basappa Mattikoppa
Date           : 20-11-2026
Technologies   : Python, Streamlit, Pandas, NumPy, Matplotlib, CSV
Description    : Analyses about 20,000 consignments over 90 days toexplain why roughly 1 in 5 deliveries is late, and showscharts that expose cheap-to-fix root causes.
'''

import matplotlib.pyplot as plt
import streamlit as st
from data import BAND_LABELS, WEEKDAYS, load_data

st.set_page_config(page_title="Delivery-Delay Control Tower", page_icon="🗼", layout="wide")

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1250px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#3b1f0f 0%,#6b3a1e 100%);}
[data-testid="stSidebar"] label p, [data-testid="stSidebar"] h3 {color: #fdf0e6 !important;}
.hero {background: linear-gradient(120deg,#3b1f0f,#d35400); padding: 28px 32px; border-radius: 16px; margin-bottom: 22px;}
.hero h1 {margin: 0; padding: 0; font-size: 2rem; color: #fff !important;}
.hero p {margin: 6px 0 0 0; color: #fde3cf; font-size: 1rem;}
.kpi-row {display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 22px;}
.kpi {background: #fff; border-radius: 14px; padding: 18px 20px; box-shadow: 0 2px 10px rgba(0,0,0,.10); border-top: 4px solid #d35400;}
.kpi-label {color: #6b5b50; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em;}
.kpi-value {color: #3b1f0f; font-size: 1.7rem; font-weight: 700; margin-top: 4px;}
.kpi-sub {color: #8a7a6f; font-size: .82rem; margin-top: 2px;}
.section {font-size: 1.2rem; font-weight: 700; margin: 28px 0 10px 0; padding-left: 10px; border-left: 5px solid #d35400;}
.finding {display: flex; gap: 14px; align-items: flex-start; background: #fff6ee; border-left: 5px solid #d35400;
          border-radius: 10px; padding: 14px 18px; margin: 10px 0; color: #3b1f0f;}
.finding .num {background: #d35400; color: #fff; border-radius: 50%; min-width: 30px; height: 30px;
               display: flex; align-items: center; justify-content: center; font-weight: 700;}
.worth {background: #e9f7ef; border-left: 5px solid #1e8e3e; padding: 16px 20px; border-radius: 10px; color: #14532d; font-size: 1.05rem;}
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"})


def kpi(label, value, sub=""):
    s = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{s}</div>'


def section(text):
    st.markdown(f'<div class="section">{text}</div>', unsafe_allow_html=True)


st.markdown('<div class="hero"><h1>🗼 Delivery-Delay Control Tower</h1>'
            '<p>An 82% on-time headline hides where the pain is. These charts show the few causes worth fixing.</p></div>',
            unsafe_allow_html=True)

df = load_data().copy()
with st.sidebar:
    st.markdown("### Controls")
    penalty = st.number_input("Late penalty (₹ per day late)", 100, 5000, 600, 50)

df["late_cost"] = df["delay_days"] * penalty
overall = df["late"].mean()

kpi_row = [
    kpi("Consignments", f"{len(df):,}", "last 90 days"),
    kpi("On-time", f"{(1 - overall) * 100:.1f}%", f"{df['late'].sum():,} late consignments"),
    kpi("Avg delay when late", f"{df.loc[df['late'], 'delay_days'].mean():.1f} days"),
    kpi("Cost of lateness", f"₹{df['late_cost'].sum() / 1e5:,.1f} L", f"at ₹{penalty} per day late"),
]
st.markdown('<div class="kpi-row">' + "".join(kpi_row) + "</div>", unsafe_allow_html=True)

# ---------- Chart 1: carrier x region heatmap ----------
heat = df.pivot_table(index="carrier", columns="region", values="late", aggfunc="mean") * 100
fig1, ax = plt.subplots(figsize=(6, 3.6))
im = ax.imshow(heat.values, cmap="Oranges")
ax.set_xticks(range(heat.shape[1]), heat.columns)
ax.set_yticks(range(heat.shape[0]), heat.index)
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        ax.text(j, i, f"{heat.values[i, j]:.0f}%", ha="center", va="center", fontweight="bold")
fig1.colorbar(im, ax=ax)
ax.set_title("Late rate by carrier and destination region")

# ---------- Chart 2: dispatch weekday ----------
wd = df.groupby("ship_weekday")["late"].mean().reindex(WEEKDAYS) * 100
fig2, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(wd.index.str[:3], wd.values, color=["#c0392b" if v > overall * 130 else "#95a5a6" for v in wd.values])
ax.axhline(overall * 100, ls="--", color="black", label=f"Overall {overall * 100:.0f}%")
ax.set_ylabel("Late rate (%)")
ax.set_title("Late rate by dispatch weekday")
ax.legend()

# ---------- Chart 3: weight band ----------
wb = df.groupby("weight_band")["late"].mean().reindex(BAND_LABELS) * 100
fig3, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(wb.index, wb.values, color="#2980b9")
ax.axhline(overall * 100, ls="--", color="black")
ax.set_ylabel("Late rate (%)")
ax.set_title("Late rate by consignment weight")

# ---------- Chart 4: Pareto of lateness cost ----------
seg = (df.assign(segment=df["carrier"] + " → " + df["region"])
         .groupby("segment")
         .agg(late_cost=("late_cost", "sum"), n=("late", "size"), late_rate=("late", "mean"))
         .sort_values("late_cost", ascending=False))
seg["cum_pct"] = seg["late_cost"].cumsum() / seg["late_cost"].sum() * 100
top = seg.head(10)
fig4, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(range(len(top)), top["late_cost"] / 1e5, color="#e67e22")
ax.set_xticks(range(len(top)), top.index, rotation=60, ha="right", fontsize=8)
ax.set_ylabel("Late cost (₹ lakh)")
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True)
ax2.plot(range(len(top)), top["cum_pct"], color="black", marker="o")
ax2.set_ylim(0, 105)
ax2.set_ylabel("Cumulative %")
ax.set_title("Where the lateness money sits (Pareto)")
fig4.tight_layout()

section("Where is the lateness coming from?")
r1 = st.columns(2)
r2 = st.columns(2)
for col, fig in zip(r1 + r2, [fig1, fig2, fig3, fig4]):
    with col:
        with st.container(border=True):
            st.pyplot(fig)
    plt.close(fig)

# ---------- Auto-generated root causes ----------
section("Root causes found")
cell = heat.stack().idxmax()
fri_sat_mask = df["ship_weekday"].isin(["Friday", "Saturday"])
fri_sat = df[fri_sat_mask]["late"].mean() * 100
rest = df[~fri_sat_mask]["late"].mean() * 100
heavy = df[df["weight_band"] == ">700 kg"]["late"].mean() * 100

findings = [
    f"<b>{cell[0]} → {cell[1]}</b> is late <b>{heat.loc[cell]:.0f}%</b> of the time versus {overall * 100:.0f}% overall.",
    f"<b>Friday and Saturday dispatches</b> are late {fri_sat:.0f}% of the time versus {rest:.0f}% on other days.",
    f"<b>Consignments above 700 kg</b> are late {heavy:.0f}% of the time.",
]
st.markdown("".join(
    f'<div class="finding"><div class="num">{i}</div><div>{t}</div></div>'
    for i, t in enumerate(findings, 1)), unsafe_allow_html=True)

# ---------- What is fixing it worth? ----------
section("What is fixing it worth?")
n_fix = st.slider("Bring the top N costly lanes down to the network average", 1, 6, 2)
fix = seg.head(n_fix)
saving = (fix["late_cost"] * (1 - overall / fix["late_rate"])).clip(lower=0).sum()
st.markdown(f'<div class="worth">Fixing the top <b>{n_fix}</b> lane(s) saves about '
            f'<b>₹{saving / 1e5:,.1f} lakh</b> over 90 days, which is '
            f'<b>{saving / df["late_cost"].sum() * 100:.0f}%</b> of the total cost of lateness.</div>',
            unsafe_allow_html=True)