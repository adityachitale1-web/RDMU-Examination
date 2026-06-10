"""
Disaster Response Coordination Simulator — Streamlit dashboard.

Run locally:   streamlit run app.py
Deploy:        push this folder to GitHub, then point Streamlit Community Cloud
               (https://share.streamlit.io) at app.py.

Implements Topic 4: Multi-Agent Systems & Game Theory.
Key concepts: MAS, Shapley value, Nash bargaining, Monte Carlo decision-making.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

import simulator as sim

# --------------------------------------------------------------------------- #
# Page config & theme constants
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Disaster Response Coordination Simulator",
    page_icon="🚨",
    layout="wide",
)

PRIMARY = "#C1440E"    # terracotta
SECONDARY = "#1C7293"  # slate teal
ACCENT = "#E8A317"     # amber
DARK = "#21295C"       # midnight
COLORMAP = {"Medical": PRIMARY, "Rescue": ACCENT, "Logistics": SECONDARY}

st.markdown(
    f"""
    <style>
    .main-title {{ font-size: 2.3rem; font-weight: 800; color: {DARK}; margin-bottom:0; }}
    .subtitle  {{ font-size: 1.05rem; color: {SECONDARY}; margin-top:0.2rem; }}
    .concept-pill {{
        display:inline-block; padding:4px 12px; margin:3px 6px 3px 0; border-radius:14px;
        background:{DARK}; color:white; font-size:0.8rem; font-weight:600;
    }}
    div[data-testid="stMetricValue"] {{ font-size: 1.7rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="main-title">🚨 Disaster Response Coordination Simulator</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Multi-Agent Systems &amp; Game Theory — Reasoning &amp; Decision Making under Uncertainty (MAIB DSC 103)</p>', unsafe_allow_html=True)
st.markdown(
    '<span class="concept-pill">Multi-Agent Systems</span>'
    '<span class="concept-pill">Shapley Value</span>'
    '<span class="concept-pill">Nash Bargaining</span>'
    '<span class="concept-pill">Monte Carlo · Uncertainty</span>',
    unsafe_allow_html=True,
)
st.divider()

# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Scenario Controls")
    severity = st.slider("Disaster severity", 0.05, 1.0, 0.6, 0.05,
                         help="Higher severity inflates each agency's demand.")
    resources = st.slider("Total resource pool (units)", 10, 60, 30, 2)
    coop_incentive = st.slider("Cooperation incentive", 0.0, 1.0, 0.6, 0.05,
                               help="Higher values push agencies toward cooperative behaviour.")
    steps = st.slider("Timeline steps", 10, 80, 40, 5)
    seed = st.number_input("Random seed", 0, 9999, 3, 1)
    st.caption("Adjust any control to recompute the whole dashboard live.")
    n_mc = st.select_slider("Monte Carlo draws / level", options=[30, 60, 120, 200], value=60)

# --------------------------------------------------------------------------- #
# Compute (cached for snappy re-runs)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def compute_scenario(severity, resources, coop_incentive, seed):
    agents, phi, shap_alloc, nash_alloc, shap_m, nash_m = sim.run_scenario(
        severity, resources, coop_incentive, seed=seed)
    agent_df = pd.DataFrame([{
        "Agency": a.name, "Weight": a.weight, "Demand": a.demand,
        "Cooperativeness": a.cooperativeness,
    } for a in agents])
    return agent_df, phi, shap_alloc, nash_alloc, shap_m, nash_m

@st.cache_data(show_spinner=False)
def compute_timeline(steps, severity, resources, coop_incentive):
    return sim.simulate_timeline(steps, severity, resources, coop_incentive)

@st.cache_data(show_spinner=False)
def compute_sensitivity(resources, n_mc):
    return sim.sensitivity_fairness_efficiency(resources, n_mc=n_mc)

agent_df, phi, shap_alloc, nash_alloc, shap_m, nash_m = compute_scenario(
    severity, resources, coop_incentive, seed)
timeline = compute_timeline(steps, severity, resources, coop_incentive)

# --------------------------------------------------------------------------- #
# Top-line performance metrics
# --------------------------------------------------------------------------- #
st.subheader("Performance Metrics (Shapley allocation)")
m1, m2, m3, m4 = st.columns(4)
m1.metric("⏱️ Avg response time", f"{shap_m['response_time_min']:.1f} min")
m2.metric("📦 Resource utilisation", f"{shap_m['utilisation']*100:.0f}%")
m3.metric("⚖️ Fairness index (Jain)", f"{shap_m['fairness_index']:.3f}")
m4.metric("🎯 Outcome score", f"{shap_m['outcome_score']:.1f}")

st.divider()

# --------------------------------------------------------------------------- #
# Row 1: coordination dashboard + payoff distribution
# --------------------------------------------------------------------------- #
c1, c2 = st.columns([1.4, 1])

with c1:
    st.markdown("#### 1 · Multi-Agent Coordination — Resource Allocation")
    names = list(shap_alloc.keys())
    fig = go.Figure()
    fig.add_bar(name="Shapley", x=names, y=[shap_alloc[n] for n in names], marker_color=PRIMARY)
    fig.add_bar(name="Bargaining", x=names, y=[nash_alloc[n] for n in names], marker_color=SECONDARY)
    fig.add_trace(go.Scatter(
        name="Demand", x=names, y=list(agent_df.set_index("Agency").loc[names, "Demand"]),
        mode="markers+lines", marker=dict(color=DARK, size=11, symbol="diamond"),
        line=dict(color=DARK, dash="dash")))
    fig.update_layout(barmode="group", height=380, margin=dict(t=10, b=10),
                      yaxis_title="Resource units", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

with c2:
    st.markdown("#### 3 · Payoff Distribution (Shapley)")
    names = list(phi.keys())
    fig = go.Figure(go.Pie(
        labels=names, values=[phi[n] for n in names], hole=0.5,
        marker=dict(colors=[COLORMAP[n] for n in names]),
        textinfo="label+percent"))
    fig.update_layout(height=380, margin=dict(t=10, b=10), showlegend=False)
    st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------- #
# Row 2: strategy-evolution timeline
# --------------------------------------------------------------------------- #
st.markdown("#### 2 · Strategy Evolution Timeline — Cooperation vs Competition")
fig = go.Figure()
fig.add_trace(go.Scatter(x=timeline.t, y=timeline.cooperation, name="Cooperation",
                         line=dict(color="#2C5F2D", width=3)))
fig.add_trace(go.Scatter(x=timeline.t, y=timeline.competition, name="Competition",
                         line=dict(color=PRIMARY, width=3)))
fig.add_trace(go.Scatter(x=timeline.t, y=timeline.severity, name="Severity",
                         line=dict(color="#888", dash="dot")))
fig.add_trace(go.Scatter(x=timeline.t, y=timeline.fairness_index, name="Fairness",
                         line=dict(color=SECONDARY, dash="dash"), yaxis="y"))
fig.update_layout(height=360, margin=dict(t=10, b=10),
                  yaxis_title="Level (0–1)", xaxis_title="Time step",
                  legend=dict(orientation="h", y=1.12))
st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------- #
# Row 3: Shapley vs Bargaining metric comparison + sensitivity
# --------------------------------------------------------------------------- #
c3, c4 = st.columns(2)

with c3:
    st.markdown("#### 4 · Shapley vs Bargaining — Metrics")
    labels = ["Response (min)", "Utilisation %", "Fairness ×100", "Outcome ×10"]
    shap_vals = [shap_m["response_time_min"], shap_m["utilisation"]*100,
                 shap_m["fairness_index"]*100, shap_m["outcome_score"]*10]
    nash_vals = [nash_m["response_time_min"], nash_m["utilisation"]*100,
                 nash_m["fairness_index"]*100, nash_m["outcome_score"]*10]
    fig = go.Figure()
    fig.add_bar(name="Shapley", x=labels, y=shap_vals, marker_color=PRIMARY)
    fig.add_bar(name="Bargaining", x=labels, y=nash_vals, marker_color=SECONDARY)
    fig.update_layout(barmode="group", height=360, margin=dict(t=10, b=10),
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

with c4:
    st.markdown("#### Sensitivity · Fairness vs Efficiency (Monte Carlo)")
    with st.spinner("Running Monte Carlo sweep…"):
        _, summary = compute_sensitivity(resources, n_mc)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=summary.coop_incentive, y=summary.fairness_index,
                             name="Fairness index", line=dict(color="#2C5F2D", width=3),
                             mode="lines+markers"))
    fig.add_trace(go.Scatter(x=summary.coop_incentive, y=summary.response_time_min/summary.response_time_min.max(),
                             name="Response time (norm.)", line=dict(color=PRIMARY, dash="dash", width=3),
                             mode="lines+markers"))
    fig.update_layout(height=360, margin=dict(t=10, b=10),
                      xaxis_title="Cooperation incentive", yaxis_title="Normalised value",
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------- #
# Detail tables
# --------------------------------------------------------------------------- #
with st.expander("🔎 Agency parameters & raw allocations"):
    show = agent_df.copy()
    show["Shapley alloc"] = show["Agency"].map(shap_alloc)
    show["Bargaining alloc"] = show["Agency"].map(nash_alloc)
    st.dataframe(show.round(2), width="stretch", hide_index=True)
    st.download_button("⬇️ Download timeline CSV",
                       timeline.to_csv(index=False).encode(),
                       file_name="strategy_timeline.csv", mime="text/csv")

st.caption("MAIB DSC 103 — Final Exam, Topic 4 · Built with Streamlit + Plotly.")
