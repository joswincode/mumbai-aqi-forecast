import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Historical Data-Based AQI Prediction & Forecasting System",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# comment this section if u wnat to connect gith hub within the website 
# st.markdown(
#     """
#     <style>
#     /* Hide top-right GitHub icon, Fork/Share toolbar, and menu */
#     #MainMenu {visibility: hidden;}
#     [data-testid="stToolbar"] {display: none !important;}
#     [data-testid="stStatusWidget"] {display: none !important;}
#     footer {display: none !important;}
#     </style>
#     """,
#     unsafe_allow_html=True,
# )

# --- CUSTOM CSS FOR PROFESSIONAL DARK DASHBOARD ---
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 3.5rem;
            padding-bottom: 2rem;
        }
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.2rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
        }
        .hero-sub {
            font-size: 0.95rem;
            color: #94a3b8;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .kpi-card {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.82rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.85rem;
            color: #cbd5e1;
            margin-top: 0.35rem;
        }
        .cat-pill {
            display: inline-block;
            padding: 0.18rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #0b1120;
            margin-left: 0.35rem;
            vertical-align: middle;
        }
        .legend-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.32rem 0.55rem;
            border-radius: 6px;
            margin-bottom: 0.3rem;
            font-size: 0.82rem;
            background: rgba(255, 255, 255, 0.04);
        }
        .legend-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            display: inline-block;
            margin-right: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Indian CPCB AQI Category Palette & Advisories
CAT_COLORS = {
    "Good": "#22c55e",
    "Satisfactory": "#84cc16",
    "Moderate": "#f97316",
    "Poor": "#f6d105",
    "Very Poor": "#ef4444",
    "Severe": "#991b1b",
}

CAT_RANGES = [
    ("Good", "0–50"),
    ("Satisfactory", "51–100"),
    ("Moderate", "101–200"),
    ("Poor", "201–300"),
    ("Very Poor", "301–400"),
    ("Severe", "401–500"),
]

ADVISORIES = {
    "Good": "Minimal impact. Safe for all outdoor activities.",
    "Satisfactory": "Minor breathing discomfort to sensitive people.",
    "Moderate": "Discomfort for people with lung/heart disease, children, and older adults.",
    "Poor": "Breathing discomfort to most people on prolonged exposure.",
    "Very Poor": "Respiratory illness on prolonged exposure. Limit outdoor exertion.",
    "Severe": "Affects healthy people and seriously impacts those with existing diseases.",
}

MODEL_COLORS = {
    "Ensemble": "#38bdf8",
    "Ridge": "#22c55e",
    "XGBoost": "#f97316",
    "GradBoost": "#a855f7",
    "RandomForest": "#ddbe5f",
    "Persistence": "#94a3b8",
    "LinearReg (level)": "#ef4444",
}


@st.cache_resource
def load_artifacts():
    return joblib.load("aqi_artifacts.joblib")


@st.cache_data
def load_raw_csv():
    if not os.path.exists("mumbai-daily-aqi.csv"):
        return None
    df = pd.read_csv(
        "mumbai-daily-aqi.csv",
        comment="#",
        header=0,
        names=["date", "aqi", "category", "main_pollutant", "completeness"],
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["aqi"] = pd.to_numeric(df["aqi"], errors="coerce")
    return df.dropna(subset=["date", "aqi"]).sort_values("date")


data = load_artifacts()
horizons = data["horizons"]
res = data["results_df"].copy()
store = data["store"]
demo_df = data["demo_df"].copy()
recent_30 = data["recent_30"]
CATS = data["cats"]
CAT_CUTS = data["cat_cuts"]
raw_df = load_raw_csv()


def to_cat_idx(vals):
    return np.digitize(vals, CAT_CUTS, right=True)


def aqi_to_cat(val):
    return CATS[int(np.digitize(val, CAT_CUTS, right=True))]


def style_plotly(fig, height=430):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(family="Inter, sans-serif", color="#e2e8f0"),
        height=height,
        margin=dict(l=20, r=20, t=55, b=85),
        legend=dict(
            orientation="h",
            title_text="",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", showline=False),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", showline=False),
    )
    return fig


def add_aqi_bands(fig, y_max=220):
    bands = [
        (0, 50, "rgba(34, 197, 94, 0.08)"),
        (50, 100, "rgba(132, 204, 22, 0.08)"),
        (100, 200, "rgba(250, 204, 21, 0.08)"),
        (200, max(250, y_max), "rgba(249, 115, 22, 0.08)"),
    ]
    for y0, y1, color in bands:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=color, line_width=0, layer="below")
    for lvl in [50, 100, 200]:
        fig.add_hline(y=lvl, line_dash="dot", line_color="rgba(148,163,184,0.35)", line_width=1)


# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 🌫️ Mumbai AQI Intelligence")
    st.caption("Avishkar Research Competition")
    st.divider()

    show_bands = st.toggle("Show CPCB AQI Color Zones", value=True)

    st.markdown("#### CPCB AQI Scale")
    for cat_name, rng_txt in CAT_RANGES:
        color = CAT_COLORS[cat_name]
        st.markdown(
            f"""
            <div class="legend-row">
                <span><span class="legend-dot" style="background:{color};"></span>{cat_name}</span>
                <span style="color:#94a3b8;">{rng_txt}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### Dataset Summary")
    st.markdown(
        """
        - **Series:** Mumbai Daily AQI (2015–2026)
        - **Split:** Chronological 70 / 10 / 20
        - **Target:** ΔAQI (change-based forecasting)
        - **Baseline:** Persistence (Tomorrow = Today)
        """
    )

# --- HERO HEADER ---
# --- HERO HEADER ---
st.markdown(
    """
    <div class="hero-box" style="text-align: center;">
        <h2 class="hero-title" style="margin: 0; padding: 0;">Historical Data-Based AQI Prediction & Forecasting System</h2>
        <p class="hero-sub">Mumbai Daily Air Quality (2015–2026) • Multi-Horizon ML Forecasting vs. Persistence Baseline</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = ["📈 Live 7-Day Forecast", "📊 Model Benchmarks", "🔍 Test-Set Explorer"]
if raw_df is not None:
    tabs.append("📅 Historical Seasonality")

tab_objs = st.tabs(tabs)

# ==========================================
# TAB 1: LIVE 7-DAY FORECAST
# ==========================================
with tab_objs[0]:
    today_aqi = float(demo_df["Today AQI"].iloc[0])
    today_cat = aqi_to_cat(today_aqi)
    today_date = recent_30.index[-1].strftime("%Y-%m-%d")

    next_day = demo_df.iloc[0]
    day_7 = demo_df.iloc[-1]
    peak_row = demo_df.loc[demo_df["Forecast AQI"].idxmax()]

    def kpi_html(label, value, badge_cat, subtext):
        bg = CAT_COLORS.get(badge_cat, "#94a3b8")
        return f"""
        <div class="kpi-card" style="border-top: 3px solid {bg};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}<span class="cat-pill" style="background:{bg};">{badge_cat}</span></div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            kpi_html("Latest Observed", f"{today_aqi:.0f}", today_cat, f"Recorded on {today_date}"),
            unsafe_allow_html=True,
        )
    with c2:
        d1_diff = float(next_day["Forecast AQI"]) - today_aqi
        st.markdown(
            kpi_html(
                f"Next-Day ({next_day['Forecast date']})",
                f"{next_day['Forecast AQI']:.0f}",
                next_day["Category"],
                f"{d1_diff:+.0f} AQI pts vs latest",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        d7_diff = float(day_7["Forecast AQI"]) - today_aqi
        st.markdown(
            kpi_html(
                f"+7 Day ({day_7['Forecast date']})",
                f"{day_7['Forecast AQI']:.0f}",
                day_7["Category"],
                f"{d7_diff:+.0f} AQI pts vs latest",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            kpi_html(
                "7-Day Peak Outlook",
                f"{peak_row['Forecast AQI']:.0f}",
                peak_row["Category"],
                f"Expected on {peak_row['Forecast date']}",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Main forecast chart + Gauge side-by-side
    col_chart, col_gauge = st.columns([2.4, 1])

    with col_chart:
        fig = go.Figure()
        if show_bands:
            add_aqi_bands(fig, y_max=max(recent_30.max(), demo_df["Forecast AQI"].max()) + 30)

        # Observed 30 days
        fig.add_trace(
            go.Scatter(
                x=recent_30.index,
                y=recent_30.values,
                mode="lines+markers",
                name="Observed (Last 30 Days)",
                line=dict(color="#38bdf8", width=2.8),
                marker=dict(size=5, color="#e0f2fe"),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.08)",
            )
        )

        # Connect last observed point to forecast smoothly
        fc_dates = [recent_30.index[-1]] + list(pd.to_datetime(demo_df["Forecast date"]))
        fc_vals = [today_aqi] + list(demo_df["Forecast AQI"].values)
        fc_colors = [CAT_COLORS[today_cat]] + [CAT_COLORS[c] for c in demo_df["Category"]]

        fig.add_trace(
            go.Scatter(
                x=fc_dates,
                y=fc_vals,
                mode="lines+markers",
                name="7-Day Forecast",
                line=dict(color="#f97316", width=3, dash="dash"),
                marker=dict(size=9, color=fc_colors, line=dict(width=1.5, color="#0f172a")),
            )
        )

        fig.update_layout(
            title="Mumbai AQI: Recent 30-Day Trend & 7-Day Forecast",
            xaxis_title="Date",
            yaxis_title="AQI (CPCB)",
            hovermode="x unified",
        )
        st.plotly_chart(style_plotly(fig, height=420), use_container_width=True)

    with col_gauge:
        next_val = float(next_day["Forecast AQI"])
        gauge_color = CAT_COLORS[next_day["Category"]]
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=next_val,
                delta={"reference": today_aqi, "increasing": {"color": "#ef4444"}, "decreasing": {"color": "#22c55e"}},
                title={"text": f"Tomorrow's AQI<br><span style='font-size:0.8em;color:{gauge_color}'>{next_day['Category']}</span>"},
                gauge={
                    "axis": {"range": [0, 300], "tickcolor": "#94a3b8"},
                    "bar": {"color": gauge_color},
                    "bgcolor": "rgba(15, 23, 42, 0.8)",
                    "steps": [
                        {"range": [0, 50], "color": "rgba(34, 197, 94, 0.22)"},
                        {"range": [50, 100], "color": "rgba(132, 204, 22, 0.22)"},
                        {"range": [100, 200], "color": "rgba(250, 204, 21, 0.22)"},
                        {"range": [200, 300], "color": "rgba(249, 115, 22, 0.25)"},
                    ],
                },
            )
        )
        st.plotly_chart(style_plotly(fig_g, height=320), use_container_width=True)
        st.info(f"**Health Advisory ({next_day['Category']}):** {ADVISORIES[next_day['Category']]}")

    # Forecast schedule table + download
    st.subheader("Forecast Schedule & Health Advisories")
    display_df = demo_df[["Forecast date", "Days ahead", "Forecast AQI", "Category"]].copy()
    display_df["Forecast AQI"] = display_df["Forecast AQI"].astype(int)
    display_df["Health Advisory"] = display_df["Category"].map(ADVISORIES)

    def highlight_cat(val):
        c = CAT_COLORS.get(val, "#94a3b8")
        return f"background-color: {c}; color: #0f172a; font-weight: 700;"

    st.dataframe(
        display_df.style.map(highlight_cat, subset=["Category"]),
        use_container_width=True,
        hide_index=True,
    )

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download 7-Day Forecast (CSV)",
        data=csv_bytes,
        file_name="mumbai_7day_aqi_forecast.csv",
        mime="text/csv",
    )

# ==========================================
# TAB 2: MODEL BENCHMARKS
# ==========================================
with tab_objs[1]:
    st.subheader("Multi-Horizon Benchmark (Untouched Test Set: 2024–2026)")

    col_m1, col_m2 = st.columns([1, 2])
    metric = col_m1.selectbox("Evaluation Metric", ["MAE", "RMSE", "MASE", "R2"], index=0)
    lower_is_better = metric != "R2"

    c_left, c_right = st.columns(2)
    with c_left:
        fig_bar = px.bar(
            res,
            x="Horizon",
            y=metric,
            color="Model",
            barmode="group",
            color_discrete_map=MODEL_COLORS,
            title=f"Test {metric} by Model & Horizon ({'Lower' if lower_is_better else 'Higher'} is Better)",
        )
        fig_bar.update_xaxes(type="category", title="Forecast Horizon (Days Ahead)")
        st.plotly_chart(style_plotly(fig_bar, height=400), use_container_width=True)

    with c_right:
        fig_line = px.line(
            res,
            x="Horizon",
            y=metric,
            color="Model",
            markers=True,
            color_discrete_map=MODEL_COLORS,
            title=f"{metric} Progression Across Horizons (+1d to +7d)",
        )
        fig_line.update_traces(line=dict(width=2.5), marker=dict(size=7))
        fig_line.update_xaxes(title="Days Ahead", tickvals=horizons)
        st.plotly_chart(style_plotly(fig_line, height=400), use_container_width=True)

    st.markdown("#### Detailed Comparison Matrix (Best per Horizon Highlighted)")
    piv = res.pivot(index="Model", columns="Horizon", values=metric).round(3)
    piv.columns = [f"+{c}d" for c in piv.columns]

    if lower_is_better:
        styled_piv = piv.style.highlight_min(axis=0, color="#14532d")
    else:
        styled_piv = piv.style.highlight_max(axis=0, color="#14532d")

    st.dataframe(styled_piv.format("{:.3f}"), use_container_width=True)

    st.success(
        "**Key Research Finding:** Predicting ΔAQI (change) consistently outperforms raw-level linear regression. "
        "Under 7-day block-bootstrap significance testing, regularized **Ridge Regression** achieves statistically "
        "significant MAE improvements over the Persistence baseline at **+2d (4.1%)**, **+5d (8.5%)**, and **+7d (8.1%)**."
    )

# ==========================================
# TAB 3: TEST-SET EXPLORER & DIAGNOSTICS
# ==========================================
with tab_objs[2]:
    st.subheader("Interactive Test-Set Explorer & Error Diagnostics")

    col_a, col_b, col_c = st.columns(3)
    h_sel = col_a.selectbox("Forecast Horizon (Days Ahead)", horizons, index=0)
    m_sel = col_b.selectbox("Model to Inspect", ["Ridge", "Ensemble", "XGBoost", "GradBoost", "RandomForest", "LinearReg (level)"])
    n_days = col_c.slider("Recent Test Days Window", min_value=60, max_value=365, value=150)

    st_h = store[h_sel]
    y_full = st_h["y"]
    p_full = st_h["P"][m_sel]
    b_full = st_h["P"]["Persistence"]

    mae_m = float(np.mean(np.abs(y_full - p_full)))
    mae_b = float(np.mean(np.abs(y_full - b_full)))
    rmse_m = float(np.sqrt(np.mean((y_full - p_full) ** 2)))
    gain_pct = 100.0 * (mae_b - mae_m) / mae_b
    cat_acc = 100.0 * float(np.mean(to_cat_idx(y_full) == to_cat_idx(p_full)))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"{m_sel} MAE (+{h_sel}d)", f"{mae_m:.2f}", delta=f"{mae_m - mae_b:+.2f} vs Persistence", delta_color="inverse")
    k2.metric(f"{m_sel} RMSE", f"{rmse_m:.2f}")
    k3.metric("Gain vs Persistence", f"{gain_pct:+.1f}%")
    k4.metric("CPCB Category Accuracy", f"{cat_acc:.1f}%")

    # Time series comparison
    idx = st_h["idx"][-n_days:]
    fig_test = go.Figure()
    if show_bands:
        add_aqi_bands(fig_test, y_max=float(np.max(y_full[-n_days:])) + 25)

    fig_test.add_trace(
        go.Scatter(x=idx, y=y_full[-n_days:], name="Actual AQI", line=dict(color="#f8fafc", width=2.4))
    )
    fig_test.add_trace(
        go.Scatter(
            x=idx,
            y=b_full[-n_days:],
            name="Persistence Baseline",
            line=dict(color="#64748b", width=1.6, dash="dot"),
        )
    )
    fig_test.add_trace(
        go.Scatter(
            x=idx,
            y=p_full[-n_days:],
            name=m_sel,
            line=dict(color=MODEL_COLORS.get(m_sel, "#f97316"), width=2.4),
        )
    )
    fig_test.update_layout(
        title=f"+{h_sel}-Day Forecast vs Actual (Last {n_days} Test Days)",
        xaxis_title="Forecast Origin Date",
        yaxis_title="AQI",
        hovermode="x unified",
    )
    st.plotly_chart(style_plotly(fig_test, height=420), use_container_width=True)

    # Residual diagnostics
    resid = y_full - p_full
    d_left, d_right = st.columns(2)

    with d_left:
        fig_sc = go.Figure()
        fig_sc.add_trace(
            go.Scatter(
                x=y_full,
                y=p_full,
                mode="markers",
                name="Test Days",
                marker=dict(color=MODEL_COLORS.get(m_sel, "#38bdf8"), opacity=0.55, size=6),
            )
        )
        lo, hi = float(min(y_full.min(), p_full.min())), float(max(y_full.max(), p_full.max()))
        fig_sc.add_trace(
            go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect Fit", line=dict(color="#ef4444", dash="dash"))
        )
        fig_sc.update_layout(title="Actual vs Predicted Scatter", xaxis_title="Actual AQI", yaxis_title="Predicted AQI")
        st.plotly_chart(style_plotly(fig_sc, height=350), use_container_width=True)

    with d_right:
        fig_hist = px.histogram(
            x=resid,
            nbins=35,
            title="Residual Distribution (Actual − Predicted)",
            labels={"x": "Error (AQI Points)"},
            color_discrete_sequence=[MODEL_COLORS.get(m_sel, "#38bdf8")],
        )
        fig_hist.add_vline(x=0, line_dash="dash", line_color="#ef4444")
        st.plotly_chart(style_plotly(fig_hist, height=350), use_container_width=True)

# ==========================================
# TAB 4: HISTORICAL SEASONALITY (FROM CSV)
# ==========================================
if raw_df is not None:
    with tab_objs[3]:
        st.subheader("Mumbai Long-Term Air Quality Patterns (2015–2026)")
        df_h = raw_df.copy()
        df_h["year"] = df_h["date"].dt.year
        df_h["month"] = df_h["date"].dt.month

        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        monthly = df_h.groupby("month")["aqi"].mean().reset_index()
        monthly["month_name"] = monthly["month"].apply(lambda m: month_names[m - 1])
        monthly["color"] = monthly["aqi"].apply(lambda v: CAT_COLORS[aqi_to_cat(v)])

        yearly = df_h.groupby("year")["aqi"].mean().reset_index()

        h1, h2 = st.columns(2)
        with h1:
            fig_m = go.Figure(
                go.Bar(
                    x=monthly["month_name"],
                    y=monthly["aqi"].round(1),
                    marker_color=monthly["color"],
                    text=monthly["aqi"].round(0).astype(int),
                    textposition="outside",
                )
            )
            fig_m.update_layout(title="Average AQI by Month (Monsoon Clean vs. Winter Peak)", yaxis_title="Mean AQI")
            st.plotly_chart(style_plotly(fig_m, height=380), use_container_width=True)

        with h2:
            fig_y = go.Figure(
                go.Scatter(
                    x=yearly["year"],
                    y=yearly["aqi"].round(1),
                    mode="lines+markers+text",
                    text=yearly["aqi"].round(0).astype(int),
                    textposition="top center",
                    line=dict(color="#38bdf8", width=3),
                    marker=dict(size=9, color="#f8fafc"),
                )
            )
            fig_y.update_layout(title="Yearly Mean AQI (Post-2023 Distribution Shift)", xaxis_title="Year", yaxis_title="Mean AQI")
            st.plotly_chart(style_plotly(fig_y, height=380), use_container_width=True)

        # Year x Month Heatmap
        piv_hm = df_h.pivot_table(index="year", columns="month", values="aqi", aggfunc="mean")
        piv_hm.columns = month_names
        fig_hm = px.imshow(
            piv_hm.round(0),
            text_auto=True,
            color_continuous_scale="YlOrRd",
            aspect="auto",
            title="Year × Month Mean AQI Heatmap",
        )
        st.plotly_chart(style_plotly(fig_hm, height=440), use_container_width=True)


