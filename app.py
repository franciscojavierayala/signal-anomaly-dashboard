"""
app.py
Satellite Signal Anomaly Dashboard

Real-time monitoring and anomaly detection for satellite telemetry signals.
Simulates a live feed from a geostationary satellite transponder and detects
anomalies using a two-stage pipeline: physical validation + Isolation Forest.

Run with:
    streamlit run app.py
"""

import time
import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from signal_generator import SignalGenerator, VARIABLES, UNITS, NOMINAL
from anomaly_detector import AnomalyDetector, OPERATIONAL_LIMITS

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Signal Anomaly Dashboard",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: #1a1d27;
        border: 1px solid #2d3147;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }
    .metric-card.anomaly {
        border-color: #ff4b4b;
        box-shadow: 0 0 12px rgba(255,75,75,0.3);
    }
    .metric-label { color: #9ca3af; font-size: 12px; font-weight: 500; letter-spacing: 0.05em; }
    .metric-value { color: #f9fafb; font-size: 24px; font-weight: 700; margin: 4px 0; }
    .metric-unit  { color: #6b7280; font-size: 11px; }
    .anomaly-badge {
        background: #ff4b4b22;
        border: 1px solid #ff4b4b;
        border-radius: 6px;
        color: #ff4b4b;
        font-size: 12px;
        font-weight: 600;
        padding: 4px 10px;
        display: inline-block;
    }
    .normal-badge {
        background: #00c85322;
        border: 1px solid #00c853;
        border-radius: 6px;
        color: #00c853;
        font-size: 12px;
        font-weight: 600;
        padding: 4px 10px;
        display: inline-block;
    }
    div[data-testid="stSidebar"] { background-color: #13161f; }
</style>
""", unsafe_allow_html=True)

COLOR_NORMAL  = "#4e9af1"
COLOR_ANOMALY = "#ff4b4b"
COLOR_BG      = "#1a1d27"
COLOR_GRID    = "#2d3147"

# ── Session state initialisation ──────────────────────────────────────────────
if "generator" not in st.session_state:
    st.session_state.generator   = SignalGenerator(anomaly_probability=0.07)
    st.session_state.detector    = AnomalyDetector(contamination=0.05)
    st.session_state.history     = []
    st.session_state.anomalies   = []
    st.session_state.running     = False
    st.session_state.total       = 0
    st.session_state.n_anomalies = 0

    warmup = st.session_state.generator.generate_history(n=150)
    st.session_state.detector.fit([s["values"] for s in warmup])
    st.session_state.history = []
    st.session_state.generator._step = 0

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛰️ Signal Anomaly Dashboard")
    st.markdown("Real-time satellite telemetry monitoring with two-stage anomaly detection.")
    st.divider()

    st.markdown("**Simulation Settings**")
    anomaly_prob = st.slider(
        "Anomaly probability per sample",
        min_value=0.01, max_value=0.20, value=0.07, step=0.01,
    )
    update_interval = st.slider(
        "Update interval (seconds)",
        min_value=0.3, max_value=2.0, value=0.6, step=0.1,
    )
    window_size = st.slider(
        "Chart window (samples)",
        min_value=40, max_value=200, value=100, step=10,
    )

    st.divider()

    # ── Start/Stop unified button ─────────────────────────────────────────────
    if st.session_state.running:
        if st.button("⏹ Stop", use_container_width=True):
            st.session_state.running = False
            st.rerun()
    else:
        if st.button("▶ Start", use_container_width=True, type="primary"):
            st.session_state.running = True
            st.session_state.generator.anomaly_probability = anomaly_prob

    # ── Fast-forward 250 samples ──────────────────────────────────────────────
    if st.button("⏩ +250 samples", use_container_width=True):
        was_running = st.session_state.running
        st.session_state.running = False
        st.session_state.generator.anomaly_probability = anomaly_prob
        for _ in range(250):
            sample    = st.session_state.generator.next_sample()
            detection = st.session_state.detector.check(sample["values"])
            sample["is_anomaly"] = detection["is_anomaly"]
            st.session_state.history.append(sample)
            st.session_state.total += 1
            if detection["is_anomaly"]:
                st.session_state.n_anomalies += 1
                last_anomaly = st.session_state.anomalies[-1] if st.session_state.anomalies else None
                is_new_event = (
                    last_anomaly is None or
                    sample["step"] - last_anomaly["step"] > 1 or
                    last_anomaly["variable"] != detection["variable"]
                )
                if is_new_event:
                    st.session_state.anomalies.append({
                        "step":      sample["step"],
                        "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
                        "stage":     detection["stage"],
                        "variable":  detection["variable"],
                        "cause":     detection["cause"],
                        "score":     detection["score"],
                    })
        st.session_state.running = was_running
        st.rerun()

    if st.button("↺ Reset", use_container_width=True):
        for key in ["generator", "detector", "history", "anomalies",
                    "running", "total", "n_anomalies"]:
            del st.session_state[key]
        st.rerun()

    st.divider()
    st.markdown("**Detection Pipeline**")
    st.markdown("""
1. **Stage 1 — Physical validation**  
   Hard rules on operating limits.

2. **Stage 2 — Isolation Forest**  
   Statistical model trained on 150 warm-up samples.
    """)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🛰️ Satellite Signal Anomaly Dashboard")
status_col, info_col = st.columns([1, 3])
with status_col:
    if st.session_state.running:
        st.markdown('<span class="anomaly-badge">● LIVE</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="normal-badge">● PAUSED</span>', unsafe_allow_html=True)
with info_col:
    st.caption("Geostationary transponder telemetry — two-stage anomaly detection pipeline")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_live, tab_analysis = st.tabs(["📡 Live Monitor", "📊 Analysis"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE MONITOR
# ═══════════════════════════════════════════════════════════════════════════════
with tab_live:
    metric_placeholder = st.empty()
    alert_placeholder  = st.empty()
    chart_placeholder  = st.empty()
    st.markdown("#### 🚨 Anomaly Log")
    table_placeholder  = st.empty()


def render_metrics(sample, detection):
    cols = metric_placeholder.columns(len(VARIABLES))
    for i, (var, unit) in enumerate(zip(VARIABLES, UNITS)):
        val = sample["values"][var]
        is_flagged = detection["is_anomaly"] and detection["variable"] == var
        card_class = "metric-card anomaly" if is_flagged else "metric-card"
        icon = "⚠️ " if is_flagged else ""
        cols[i].markdown(f"""
        <div class="{card_class}">
            <div class="metric-label">{icon}{var}</div>
            <div class="metric-value">{val:.2f}</div>
            <div class="metric-unit">{unit}</div>
        </div>
        """, unsafe_allow_html=True)


def render_alert(detection, sample):
    if detection["is_anomaly"]:
        stage_label = "Stage 1 — Physical" if detection["stage"] == 1 else "Stage 2 — Statistical"
        score_text  = f" | Score: {detection['score']:.4f}" if detection["score"] else ""
        alert_placeholder.error(
            f"🚨 **ANOMALY DETECTED** [{stage_label}{score_text}]  \n"
            f"**Cause:** {detection['cause']}"
        )
    else:
        alert_placeholder.success("✅ Signal nominal — all parameters within operating limits")


def render_charts(history, window):
    recent = history[-window:]
    steps  = [s["step"] for s in recent]

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=VARIABLES,
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )
    positions = [(1,1), (1,2), (2,1), (2,2), (3,1)]

    for idx, (var, unit) in enumerate(zip(VARIABLES, UNITS)):
        row, col = positions[idx]
        vals = [s["values"][var] for s in recent]

        fig.add_trace(go.Scatter(
            x=steps, y=vals,
            mode="lines",
            line=dict(color=COLOR_NORMAL, width=1.5),
            showlegend=False,
            hovertemplate=f"%{{y:.3f}} {unit}<extra>{var}</extra>",
        ), row=row, col=col)

        a_steps = [s["step"] for s in recent if s["is_anomaly"]]
        a_vals  = [s["values"][var] for s in recent if s["is_anomaly"]]
        if a_steps:
            fig.add_trace(go.Scatter(
                x=a_steps, y=a_vals,
                mode="markers",
                marker=dict(color=COLOR_ANOMALY, size=8, symbol="circle",
                            line=dict(color="white", width=1)),
                showlegend=False,
                hovertemplate=f"⚠️ %{{y:.3f}} {unit}<extra>Anomaly</extra>",
            ), row=row, col=col)

        mean, std = NOMINAL[var]
        fig.add_hrect(
            y0=mean - 2*std, y1=mean + 2*std,
            fillcolor="rgba(78,154,241,0.06)", line_width=0,
            row=row, col=col,
        )
        fig.update_yaxes(title_text=unit, row=row, col=col,
                         gridcolor=COLOR_GRID, zeroline=False)
        fig.update_xaxes(gridcolor=COLOR_GRID, row=row, col=col)

    fig.update_layout(
        height=560,
        paper_bgcolor=COLOR_BG, plot_bgcolor=COLOR_BG,
        font=dict(color="#9ca3af", size=11),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"chart_{steps[-1]}")


def render_anomaly_table(anomalies):
    if not anomalies:
        table_placeholder.info("No anomalies detected yet.")
        return
    rows = []
    for a in reversed(anomalies):
        rows.append({
            "Step":      a["step"],
            "Timestamp": a["timestamp"],
            "Stage":     f"Stage {a['stage']}",
            "Variable":  a["variable"] or "—",
            "Cause":     a["cause"][:80] + ("..." if len(a["cause"]) > 80 else ""),
            "IF Score":  f"{a['score']:.4f}" if a["score"] else "N/A (Stage 1)",
        })
    table_placeholder.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
        height=385,
    )


# ── Initial render ────────────────────────────────────────────────────────────
history = st.session_state.history
if history:
    last = history[-1]
    detection = st.session_state.detector.check(last["values"])
    render_metrics(last, detection)
    render_alert(detection, last)
    render_charts(history, window_size)
render_anomaly_table(st.session_state.anomalies)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_analysis:

    history = st.session_state.history
    anomalies = st.session_state.anomalies
    n_total = len(history)
    n_anom  = len(anomalies)

    if n_total < 20:
        st.info("Start the live feed and collect at least 20 samples to see the analysis.")
    else:
        # ── Summary KPIs ──────────────────────────────────────────────────────
        st.markdown("### 📈 Session Summary")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Samples",    n_total)
        k2.metric("Anomalies Detected", n_anom)
        k3.metric("Anomaly Rate",
                  f"{n_anom / n_total * 100:.1f}%" if n_total else "—")
        stage1 = sum(1 for a in anomalies if a["stage"] == 1)
        stage2 = n_anom - stage1
        k4.metric("Stage 1 / Stage 2", f"{stage1} / {stage2}")

        st.divider()

        # ── Variable distributions ─────────────────────────────────────────────
        st.markdown("### 🔬 Variable Distributions")
        st.caption("Blue = nominal samples · Red = anomalous samples · Dashed lines = operational limits")

        normal_samples  = [s for s in history if not s["is_anomaly"]]
        anomaly_samples = [s for s in history if s["is_anomaly"]]

        fig_dist = make_subplots(
            rows=2, cols=3,
            subplot_titles=VARIABLES + [""],
            vertical_spacing=0.15,
            horizontal_spacing=0.08,
        )
        positions_dist = [(1,1),(1,2),(1,3),(2,1),(2,2)]

        for idx, (var, unit) in enumerate(zip(VARIABLES, UNITS)):
            row, col = positions_dist[idx]

            normal_vals  = [s["values"][var] for s in normal_samples]
            anomaly_vals = [s["values"][var] for s in anomaly_samples]

            fig_dist.add_trace(go.Histogram(
                x=normal_vals, name="Nominal",
                marker_color=COLOR_NORMAL, opacity=0.7,
                nbinsx=30, showlegend=(idx == 0),
            ), row=row, col=col)

            if anomaly_vals:
                fig_dist.add_trace(go.Histogram(
                    x=anomaly_vals, name="Anomaly",
                    marker_color=COLOR_ANOMALY, opacity=0.8,
                    nbinsx=20, showlegend=(idx == 0),
                ), row=row, col=col)

            lo, hi = OPERATIONAL_LIMITS[var]
            for limit_val, dash in [(lo, "dash"), (hi, "dash")]:
                fig_dist.add_vline(
                    x=limit_val, line_dash=dash, line_color="#f59e0b",
                    line_width=1.5, row=row, col=col,
                )

            mean, _ = NOMINAL[var]
            fig_dist.add_vline(
                x=mean, line_dash="dot", line_color="#00c853",
                line_width=1.5, row=row, col=col,
            )

            fig_dist.update_xaxes(title_text=unit, row=row, col=col, gridcolor=COLOR_GRID)
            fig_dist.update_yaxes(title_text="Count", row=row, col=col, gridcolor=COLOR_GRID)

        fig_dist.update_layout(
            height=500, barmode="overlay",
            paper_bgcolor=COLOR_BG, plot_bgcolor=COLOR_BG,
            font=dict(color="#9ca3af", size=11),
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(bgcolor="#1a1d27", bordercolor="#2d3147"),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

        st.divider()

        # ── Correlation matrix ─────────────────────────────────────────────────
        st.markdown("### 🔗 Correlation Matrix")
        st.caption("Pearson correlation between all telemetry variables across the full session.")

        col_corr, col_scatter = st.columns([1, 1])

        with col_corr:
            df_all = pd.DataFrame([s["values"] for s in history])
            corr   = df_all.corr().round(3)

            fig_corr = go.Figure(go.Heatmap(
                z=corr.values,
                x=corr.columns.tolist(),
                y=corr.index.tolist(),
                colorscale="RdBu",
                zmid=0, zmin=-1, zmax=1,
                text=corr.values.round(2),
                texttemplate="%{text}",
                textfont=dict(size=11),
                hovertemplate="%{y} × %{x}: %{z:.3f}<extra></extra>",
            ))
            fig_corr.update_layout(
                height=380,
                paper_bgcolor=COLOR_BG, plot_bgcolor=COLOR_BG,
                font=dict(color="#9ca3af", size=11),
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis=dict(tickangle=-30),
            )
            st.plotly_chart(fig_corr, use_container_width=True)

        with col_scatter:
            st.markdown("**Scatter plot**")

            # ── Variable selectors ────────────────────────────────────────────
            var_options = VARIABLES
            sc_col1, sc_col2 = st.columns(2)
            with sc_col1:
                x_var = st.selectbox("X axis", var_options,
                                     index=var_options.index("SNR"),
                                     key="scatter_x")
            with sc_col2:
                y_var = st.selectbox("Y axis", var_options,
                                     index=var_options.index("BER"),
                                     key="scatter_y")

            x_unit = UNITS[VARIABLES.index(x_var)]
            y_unit = UNITS[VARIABLES.index(y_var)]

            x_n = [s["values"][x_var] for s in normal_samples]
            y_n = [s["values"][y_var] for s in normal_samples]
            x_a = [s["values"][x_var] for s in anomaly_samples]
            y_a = [s["values"][y_var] for s in anomaly_samples]

            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(
                x=x_n, y=y_n, mode="markers",
                marker=dict(color=COLOR_NORMAL, size=5, opacity=0.5),
                name="Nominal",
            ))
            if x_a:
                fig_sc.add_trace(go.Scatter(
                    x=x_a, y=y_a, mode="markers",
                    marker=dict(color=COLOR_ANOMALY, size=8, opacity=0.9,
                                line=dict(color="white", width=1)),
                    name="Anomaly",
                ))
            fig_sc.update_layout(
                height=340,
                xaxis_title=f"{x_var} ({x_unit})",
                yaxis_title=f"{y_var} ({y_unit})",
                paper_bgcolor=COLOR_BG, plot_bgcolor=COLOR_BG,
                font=dict(color="#9ca3af", size=11),
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis=dict(gridcolor=COLOR_GRID),
                yaxis=dict(gridcolor=COLOR_GRID),
                legend=dict(bgcolor="#1a1d27", bordercolor="#2d3147"),
            )
            st.plotly_chart(fig_sc, use_container_width=True)

        st.divider()

        # ── Anomaly breakdown ──────────────────────────────────────────────────
        st.markdown("### 🚨 Anomaly Breakdown")

        if not anomalies:
            st.info("No anomalies detected yet.")
        else:
            col_var, col_timeline = st.columns([1, 2])

            with col_var:
                st.markdown("**By triggered variable**")
                var_counts = {}
                for a in anomalies:
                    v = a["variable"] or "Unknown"
                    var_counts[v] = var_counts.get(v, 0) + 1
                fig_var = go.Figure(go.Bar(
                    x=list(var_counts.values()),
                    y=list(var_counts.keys()),
                    orientation="h",
                    marker_color="#9b5de5",
                    opacity=0.85,
                ))
                fig_var.update_layout(
                    height=280,
                    paper_bgcolor=COLOR_BG, plot_bgcolor=COLOR_BG,
                    font=dict(color="#9ca3af", size=11),
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis=dict(gridcolor=COLOR_GRID, title="Count"),
                    yaxis=dict(gridcolor=COLOR_GRID),
                )
                st.plotly_chart(fig_var, use_container_width=True)

            with col_timeline:
                st.markdown("**Anomaly rate over time (rolling 20-sample window)**")
                steps_all  = [s["step"] for s in history]
                anomaly_steps = set(a["step"] for a in anomalies)
                anom_flags = [1 if s["step"] in anomaly_steps else 0 for s in history]
                rolling_rate = pd.Series(anom_flags).rolling(20, min_periods=1).mean() * 100

                fig_rate = go.Figure()
                fig_rate.add_trace(go.Scatter(
                    x=steps_all, y=rolling_rate,
                    mode="lines", fill="tozeroy",
                    line=dict(color=COLOR_ANOMALY, width=2),
                    fillcolor="rgba(255,75,75,0.15)",
                    name="Anomaly rate %",
                ))
                fig_rate.update_layout(
                    height=280,
                    paper_bgcolor=COLOR_BG, plot_bgcolor=COLOR_BG,
                    font=dict(color="#9ca3af", size=11),
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis=dict(gridcolor=COLOR_GRID, title="Sample"),
                    yaxis=dict(gridcolor=COLOR_GRID, title="%", range=[0, 100]),
                    showlegend=False,
                )
                st.plotly_chart(fig_rate, use_container_width=True)

        st.divider()

        # ── Descriptive statistics table ───────────────────────────────────────
        st.markdown("### 📋 Descriptive Statistics")
        st.caption("Full session — nominal vs anomalous samples compared.")

        rows_stats = []
        for var, unit in zip(VARIABLES, UNITS):
            n_vals = [s["values"][var] for s in normal_samples]  if normal_samples  else [0]
            a_vals = [s["values"][var] for s in anomaly_samples] if anomaly_samples else [0]
            lo, hi = OPERATIONAL_LIMITS[var]
            rows_stats.append({
                "Variable":        f"{var} ({unit})",
                "Nominal Mean":    f"{np.mean(n_vals):.3f}",
                "Nominal Std":     f"{np.std(n_vals):.3f}",
                "Nominal Min/Max": f"{np.min(n_vals):.2f} / {np.max(n_vals):.2f}",
                "Anomaly Mean":    f"{np.mean(a_vals):.3f}" if anomaly_samples else "—",
                "Anomaly Std":     f"{np.std(a_vals):.3f}"  if anomaly_samples else "—",
                "Op. Limits":      f"[{lo}, {hi}]",
            })
        st.dataframe(pd.DataFrame(rows_stats), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE LOOP
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.running:
    sample    = st.session_state.generator.next_sample()
    detection = st.session_state.detector.check(sample["values"])

    sample["is_anomaly"] = detection["is_anomaly"]

    st.session_state.history.append(sample)
    st.session_state.total += 1

    if detection["is_anomaly"]:
        st.session_state.n_anomalies += 1
        last_anomaly = st.session_state.anomalies[-1] if st.session_state.anomalies else None
        is_new_event = (
            last_anomaly is None or
            sample["step"] - last_anomaly["step"] > 1 or
            last_anomaly["variable"] != detection["variable"]
        )
        if is_new_event:
            st.session_state.anomalies.append({
                "step":      sample["step"],
                "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
                "stage":     detection["stage"],
                "variable":  detection["variable"],
                "cause":     detection["cause"],
                "score":     detection["score"],
            })

    render_metrics(sample, detection)
    render_alert(detection, sample)
    render_charts(st.session_state.history, window_size)
    render_anomaly_table(st.session_state.anomalies)

    time.sleep(update_interval)
    st.rerun()