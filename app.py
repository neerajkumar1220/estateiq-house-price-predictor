import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# Path setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)

from data_processing import (
    load_raw_data, clean_data, get_dataset_stats,
    ALL_FEATURES, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN,
)

from train_model import (
    load_model, load_metrics, train_and_save_model,
    MODEL_PATH, METRICS_PATH
)

from prediction import (
    make_prediction, get_similar_properties, compute_price_percentile
)

import visualizations as viz

# Page configuration MUST come before other Streamlit commands
st.set_page_config(
    page_title="EstateIQ — House Price Intelligence",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)



# Global CSS — deep navy palette, Inter typography
st.markdown("""
<style>
/* Property Details labels */
label {
    color: white !important;
}

/* ──── Google Font ──── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ──── Base overrides ──── */
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
    background-color: #0A1628 !important;
    color: #E2E8F0 !important;
}
[data-testid="stAppViewContainer"] { background-color: #0A1628; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F1B2D 0%, #0A1628 100%) !important;
    border-right: 1px solid #1E3A5F;
}
[data-testid="stSidebar"] * { color: #CBD5E1 !important; }
[data-testid="stSidebar"] .stSelectbox label { color: #94A3B8 !important; }

/* ──── Sidebar nav button ──── */
.nav-btn {
    display: flex; align-items: center; gap: 10px;
    padding: 11px 16px; border-radius: 8px;
    margin-bottom: 4px; cursor: pointer;
    transition: all 0.25s ease;
    color: #FFFFFF !important; font-size: 14px;
    font-weight: 500; text-decoration: none;
    border: none; background: #2E7D5B; width: 100%;
}
.nav-btn:hover { background: #145A3D; color: #FFFFFF !important; }
.nav-btn.active {
    background: #145A3D;
    color: #FFFFFF !important;
    border-left: 3px solid #2DD4BF;
}

/* ──── KPI card ──── */
.kpi-card {
    background: linear-gradient(135deg, #162236 0%, #0F1B2D 100%);
    border: 1px solid #1E3A5F; border-radius: 12px;
    padding: 20px 24px; text-align: center;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.kpi-card:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(45,212,191,0.1); }
.kpi-value { font-size: 28px; font-weight: 700; color: #2DD4BF; line-height: 1.2; }
.kpi-label { font-size: 12px; color: #64748B; font-weight: 500;
             text-transform: uppercase; letter-spacing: 0.8px; margin-top: 4px; }
.kpi-sub { font-size: 11px; color: #475569; margin-top: 2px; }

/* ──── Section headers ──── */
.section-header {
    font-size: 22px; font-weight: 700; color: #F1F5F9;
    border-left: 4px solid #2DD4BF; padding-left: 14px;
    margin: 28px 0 16px 0; letter-spacing: -0.3px;
}
.page-header {
    font-size: 30px; font-weight: 700; color: #F8FAFC;
    letter-spacing: -0.5px; margin-bottom: 4px;
}
.page-sub { font-size: 15px; color: #64748B; margin-bottom: 24px; }

/* ──── Prediction result card ──── */
.prediction-card {
    background: linear-gradient(135deg, #0F2744 0%, #0F1B2D 100%);
    border: 1px solid #2DD4BF; border-radius: 16px;
    padding: 32px 36px; text-align: center;
    box-shadow: 0 0 40px rgba(45,212,191,0.12);
}
.pred-label { font-size: 13px; color: #64748B; text-transform: uppercase;
              letter-spacing: 1px; font-weight: 600; }
.pred-price { font-size: 48px; font-weight: 800; color: #2DD4BF;
              letter-spacing: -1px; line-height: 1.1; margin: 8px 0; }
.pred-sub { font-size: 13px; color: #475569; }

/* ──── Feature detail row ──── */
.detail-chip {
    display: inline-block; background: #1E3A5F; border-radius: 20px;
    padding: 4px 12px; margin: 3px; font-size: 12px; color: #94A3B8;
}

/* ──── Info box ──── */
.info-box {
    background: #162236; border: 1px solid #1E3A5F; border-radius: 10px;
    padding: 16px 20px; margin: 12px 0; font-size: 14px; color: #94A3B8;
    line-height: 1.7;
}
.info-box b { color: #CBD5E1; }

/* ──── Metric badge ──── */
.metric-badge {
    background: linear-gradient(135deg, #162236, #0F1B2D);
    border: 1px solid #1E3A5F; border-radius: 10px;
    padding: 16px 20px; text-align: center;
}
.metric-val { font-size: 26px; font-weight: 700; color: #3B82F6; }
.metric-lbl { font-size: 11px; color: #64748B; text-transform: uppercase;
              letter-spacing: 0.8px; margin-top: 4px; }
.metric-desc { font-size: 12px; color: #475569; margin-top: 6px; line-height: 1.5; }

/* ──── Brand header in sidebar ──── */
.brand-header {
    padding: 20px 16px 16px;
    border-bottom: 1px solid #1E3A5F;
    margin-bottom: 16px;
}
.brand-title { font-size: 20px; font-weight: 800; color: #F8FAFC; letter-spacing: -0.3px; }
.brand-accent { color: #2DD4BF; }
.brand-sub { font-size: 11px; color: #475569; margin-top: 2px; }

/* ──── Disclaimer ──── */
.disclaimer {
    background: #0F1B2D; border: 1px solid #2C3E50; border-radius: 8px;
    padding: 12px 16px; font-size: 12px; color: #475569;
    margin-top: 20px; line-height: 1.6;
}

/* ──── Data table ──── */
[data-testid="stDataFrame"] { border: 1px solid #1E3A5F; border-radius: 8px; }

/* ──── Input widgets ──── */
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background: #0F1B2D !important;
    border-color: #1E3A5F !important;
    color: #E2E8F0 !important;
}
[data-testid="stSlider"] { accent-color: #2DD4BF; }


/* ──── Button styling ──── */
.stButton > button,
[data-testid="stFormSubmitButton"] button {
    background: #2DD4BF !important;
    color: #0A1628 !important;
    font-weight: 700 !important;
    border: 1px solid #2DD4BF !important;
    border-radius: 8px !important;
    padding: 10px 28px !important;
    font-size: 15px !important;
    transition: all 0.25s ease !important;
}

/* Hover effect */
.stButton > button:hover,
[data-testid="stFormSubmitButton"] button:hover {
    background: #0891B2 !important;
    color: #FFFFFF !important;
    border: 1px solid #0891B2 !important;
    box-shadow: 0 4px 15px rgba(45, 212, 191, 0.25) !important;
    opacity: 1 !important;
}

/* Focus effect */
.stButton > button:focus,
[data-testid="stFormSubmitButton"] button:focus {
    background: #0891B2 !important;
    color: #FFFFFF !important;
    outline: 2px solid #2DD4BF !important;
    outline-offset: 2px !important;
}

/* Active effect */
.stButton > button:active,
[data-testid="stFormSubmitButton"] button:active {
    background: #0E7490 !important;
    color: #FFFFFF !important;
}

/* ──── Sidebar navigation buttons ──── */
[data-testid="stSidebar"] .stButton > button {
    background: #2E7D5B !important;
    color: #FFFFFF !important;
    border: 1px solid #2E7D5B !important;
    transition: background 0.25s ease, border-color 0.25s ease, color 0.25s ease, box-shadow 0.25s ease !important;
}
[data-testid="stSidebar"] .stButton > button * {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stSidebar"] .stButton > button:focus,
[data-testid="stSidebar"] .stButton > button:active {
    background: #145A3D !important;
    color: #FFFFFF !important;
    border: 1px solid #145A3D !important;
    box-shadow: 0 4px 12px rgba(20, 90, 61, 0.35) !important;
}
[data-testid="stSidebar"] .stButton > button:hover *,
[data-testid="stSidebar"] .stButton > button:focus *,
[data-testid="stSidebar"] .stButton > button:active * {
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cached data & model loading
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_clean_data():
    """Load and clean dataset once; cache in session."""
    raw = load_raw_data()
    return clean_data(raw)


@st.cache_resource(show_spinner=False)
def load_trained_model():
    """Load (or train) the MLR pipeline once; cache as resource."""
    return load_model()


@st.cache_data(show_spinner=False)
def load_test_predictions():
    """Load saved test set predictions for Model Performance page."""
    path = os.path.join(BASE_DIR, "models", "test_predictions.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="brand-header">
            <div class="brand-title"><span class="brand-accent">Estate</span>IQ</div>
            <div class="brand-sub">House Price Intelligence · King County, WA</div>
        </div>
        """, unsafe_allow_html=True)

        pages = {
            "🏠  Dashboard":             "Dashboard",
            "🔮  Predict Property Price": "Predict",
            "📊  Market Insights":        "Insights",
            "🗂️  Dataset Explorer":       "Explorer",
            "📈  Model Performance":      "Performance",
            "📖  About the Model":        "About",
        }

        if "page" not in st.session_state:
            st.session_state.page = "Dashboard"

        for label, page_id in pages.items():
            active = "active" if st.session_state.page == page_id else ""
            if st.button(label, key=f"nav_{page_id}", width="stretch"):
                st.session_state.page = page_id
                st.rerun()

        st.markdown("---")
        st.markdown("""
        <div style="padding:8px 16px">
            <div style="font-size:11px; color:white;">Dataset</div>
            <div style="font-size:12px; color:white; margin-top:2px;">
                King County, WA<br>House Sales (2014–2015)
            </div>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 1 — Dashboard
# ---------------------------------------------------------------------------

def page_dashboard(df, stats):
    st.markdown('<div class="page-header">📊 Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Real estate overview for King County, Washington — based on actual sale records.</div>', unsafe_allow_html=True)

    # KPI row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpis = [
        (c1, f"{stats['total_records']:,}", "Total Properties", "After data cleaning"),
        (c2, f"${stats['avg_price']:,.0f}", "Avg. Sale Price", "USD (all properties)"),
        (c3, f"${stats['median_price']:,.0f}", "Median Sale Price", "Typical property"),
        (c4, f"{stats['avg_sqft']:,.0f} sq ft", "Avg. Living Area", "sqft_living"),
        (c5, f"{stats['unique_cities']}", "Cities / Areas", "In the dataset"),
        (c6, f"{stats['pct_renovated']:.1f}%", "Renovated", "Has renovation record"),
    ]
    for col, val, label, sub in kpis:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-value">{val}</div>
                <div class="kpi-label">{label}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")

    # Price range cards
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
        <div class="kpi-card" style="text-align:left;">
            <span class="kpi-label">Price Range</span>
            <div style="display:flex; justify-content:space-between; margin-top:10px;">
                <div>
                    <div style="font-size:11px; color:#64748B;">Minimum</div>
                    <div style="font-size:20px; font-weight:700; color:#3B82F6;">${stats['min_price']:,.0f}</div>
                </div>
                <div>
                    <div style="font-size:11px; color:#64748B;">Maximum</div>
                    <div style="font-size:20px; font-weight:700; color:#2DD4BF;">${stats['max_price']:,.0f}</div>
                </div>
                <div>
                    <div style="font-size:11px; color:#64748B;">Std. Dev</div>
                    <div style="font-size:20px; font-weight:700; color:#6366F1;">${stats['std_price']:,.0f}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="kpi-card" style="text-align:left;">
            <span class="kpi-label">Property Profiles</span>
            <div style="display:flex; justify-content:space-between; margin-top:10px;">
                <div>
                    <div style="font-size:11px; color:#64748B;">Avg. Bedrooms</div>
                    <div style="font-size:20px; font-weight:700; color:#2DD4BF;">{stats['avg_bedrooms']:.1f}</div>
                </div>
                <div>
                    <div style="font-size:11px; color:#64748B;">Avg. Bathrooms</div>
                    <div style="font-size:20px; font-weight:700; color:#3B82F6;">{stats['avg_bathrooms']:.1f}</div>
                </div>
                <div>
                    <div style="font-size:11px; color:#64748B;">Waterfront</div>
                    <div style="font-size:20px; font-weight:700; color:#6366F1;">{stats['waterfront_count']}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Price Distribution</div>', unsafe_allow_html=True)
    st.plotly_chart(viz.price_distribution_chart(df), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Living Area vs. Price</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.sqft_vs_price_chart(df), width="stretch")
    with col2:
        st.markdown('<div class="section-header">Price by Bedrooms</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.bedrooms_vs_price_chart(df), width="stretch")

    st.markdown('<div class="section-header">Average Price by City</div>', unsafe_allow_html=True)
    st.plotly_chart(viz.avg_price_by_city_chart(df), width="stretch")

    st.markdown('<div class="section-header">Feature Correlation</div>', unsafe_allow_html=True)
    st.plotly_chart(viz.correlation_heatmap(df), width="stretch")


# ---------------------------------------------------------------------------
# Page 2 — Predict Property Price
# ---------------------------------------------------------------------------

def page_predict(df, stats, pipeline):
    st.markdown('<div class="page-header">🔮 Predict Property Price</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Enter a property profile below to get an MLR-based price estimate.</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <b>How it works:</b> A Multiple Linear Regression model trained on 4,551 King County, WA property sales
        will estimate the market value of your described property.
        All predictions come from the <b>trained ML pipeline</b> — no hard-coded values.
    </div>
    """, unsafe_allow_html=True)

    with st.form("prediction_form", clear_on_submit=False):
        st.markdown('<div class="section-header">Property Details</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            city = st.selectbox(
                "📍 City / Area",
                options=sorted(df["city"].unique().tolist()),
                index=sorted(df["city"].unique().tolist()).index("Seattle")
                if "Seattle" in df["city"].values else 0,
                help="Select the property's city or area.",
            )
            bedrooms = st.number_input(
                "🛏️ Bedrooms",
                min_value=0, max_value=9, value=3, step=1,
                help="Number of bedrooms (0–9).",
            )
            bathrooms = st.selectbox(
                "🚿 Bathrooms",
                options=sorted(df["bathrooms"].dropna().unique().tolist()),
                index=sorted(df["bathrooms"].dropna().unique().tolist()).index(2.0)
                if 2.0 in df["bathrooms"].values else 0,
                help="Number of bathrooms (can be fractional in this dataset).",
            )

        with col2:
            sqft_living = st.number_input(
                "📐 Living Area (sq ft)",
                min_value=370, max_value=13540, value=1980, step=50,
                help="Interior living area in square feet.",
            )
            sqft_lot = st.number_input(
                "🌿 Lot Size (sq ft)",
                min_value=638, max_value=100000, value=7683, step=100,
                help="Total lot / land area in square feet (capped at 100,000 for usability).",
            )
            floors = st.selectbox(
                "🏢 Floors",
                options=sorted(df["floors"].dropna().unique().tolist()),
                index=sorted(df["floors"].dropna().unique().tolist()).index(1.0)
                if 1.0 in df["floors"].values else 0,
            )

        with col3:
            yr_built = st.number_input(
                "🏗️ Year Built",
                min_value=1900, max_value=2014, value=1990, step=1,
            )
            condition = st.select_slider(
                "⭐ Condition",
                options=[1, 2, 3, 4, 5],
                value=3,
                format_func=lambda x: {1:"Poor", 2:"Fair", 3:"Average", 4:"Good", 5:"Excellent"}[x],
            )
            view = st.select_slider(
                "🌅 View Quality",
                options=[0, 1, 2, 3, 4],
                value=0,
                format_func=lambda x: {0:"None", 1:"Fair", 2:"Average", 3:"Good", 4:"Excellent"}[x],
            )

        st.markdown("---")
        col4, col5 = st.columns(2)
        with col4:
            waterfront = st.checkbox("🌊 Waterfront Property", value=False)
            was_renovated = st.checkbox("🔨 Has Been Renovated", value=False)
        with col5:
            sqft_above = st.number_input(
                "🏠 Above-Ground Living Area (sq ft)",
                min_value=370, max_value=13540,
                value=min(sqft_living, 1340), step=50,
                help="Above-grade living space. Should be ≤ Living Area.",
            )
            sqft_basement = st.number_input(
                "🔒 Basement Area (sq ft)",
                min_value=0, max_value=5000, value=0, step=50,
                help="Finished basement area in square feet.",
            )

        st.markdown("")
        col_btn1, col_btn2, _ = st.columns([2, 1, 4])
        with col_btn1:
            submitted = st.form_submit_button("🔮 Estimate Property Price", width="stretch")
        with col_btn2:
            reset_btn = st.form_submit_button("↺ Reset", width="stretch")

    # ── Process prediction ──
    if submitted:
        # Basic validation
        if sqft_above > sqft_living:
            st.warning("⚠️ Above-ground area cannot exceed total living area. Adjusting to match.")
            sqft_above = sqft_living

        input_dict = {
            "bedrooms": float(bedrooms),
            "bathrooms": float(bathrooms),
            "sqft_living": float(sqft_living),
            "sqft_lot": float(sqft_lot),
            "floors": float(floors),
            "waterfront": int(waterfront),
            "view": int(view),
            "condition": int(condition),
            "sqft_above": float(sqft_above),
            "sqft_basement": float(sqft_basement),
            "yr_built": float(yr_built),
            "was_renovated": int(was_renovated),
            "city": city,
        }

        # Run prediction through the actual MLR pipeline
        try:
            predicted_price = make_prediction(pipeline, input_dict)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            return

        percentile = compute_price_percentile(df, predicted_price)
        similar_props = get_similar_properties(df, input_dict, n=5)

        # ── Result card ──
        st.markdown("")
        c1, c2, c3 = st.columns([1, 2, 1])
        with c2:
            cond_map = {1:"Poor", 2:"Fair", 3:"Average", 4:"Good", 5:"Excellent"}
            view_map = {0:"None", 1:"Fair", 2:"Average", 3:"Good", 4:"Excellent"}
            extra_chips = (
                (' <span class="detail-chip">🌊 Waterfront</span>' if waterfront else '')
                + (' <span class="detail-chip">🔨 Renovated</span>' if was_renovated else '')
            )
            st.markdown(f"""
            <div class="prediction-card">
                <div class="pred-label">Estimated Property Value</div>
                <div class="pred-price">${predicted_price:,.0f}</div>
                <div class="pred-sub">Based on King County MLR model · USD</div>
                <div style="margin-top:16px; border-top:1px solid #1E3A5F; padding-top:14px;">
                    <div style="font-size:12px; color:#64748B; margin-bottom:8px;">PROPERTY PROFILE</div>
                    <div>
                        <span class="detail-chip">📍 {city}</span>
                        <span class="detail-chip">🛏️ {bedrooms} beds</span>
                        <span class="detail-chip">🚿 {bathrooms} baths</span>
                        <span class="detail-chip">📐 {sqft_living:,} sq ft</span>
                        <span class="detail-chip">🏢 {floors} floors</span>
                        <span class="detail-chip">🏗️ Built {yr_built}</span>
                        <span class="detail-chip">⭐ {cond_map[condition]}</span>
                        <span class="detail-chip">🌅 View: {view_map[view]}</span>{extra_chips}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")
        # Comparison row
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"""
            <div class="metric-badge">
                <div class="metric-val">${stats['median_price']:,.0f}</div>
                <div class="metric-lbl">Dataset Median</div>
                <div class="metric-desc">Typical sale price across all properties</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            diff = predicted_price - stats['median_price']
            sign = "+" if diff >= 0 else ""
            color = "#2DD4BF" if diff >= 0 else "#F87171"
            st.markdown(f"""
            <div class="metric-badge">
                <div class="metric-val" style="color:{color}">{sign}${diff:,.0f}</div>
                <div class="metric-lbl">vs. Median</div>
                <div class="metric-desc">Difference from the dataset median price</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="metric-badge">
                <div class="metric-val">{percentile:.0f}th</div>
                <div class="metric-lbl">Percentile</div>
                <div class="metric-desc">Higher than {percentile:.0f}% of dataset properties</div>
            </div>""", unsafe_allow_html=True)

        # Charts
        st.markdown('<div class="section-header">Market Position</div>', unsafe_allow_html=True)
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.plotly_chart(viz.prediction_gauge(predicted_price, stats["median_price"]),
                            width="stretch")
        with col_chart2:
            st.plotly_chart(viz.price_distribution_with_prediction(df, predicted_price),
                            width="stretch")

        # Similar properties
        st.markdown('<div class="section-header">Similar Properties in Dataset</div>', unsafe_allow_html=True)
        disp_cols = ["city", "bedrooms", "bathrooms", "sqft_living", "condition", "yr_built", "price"]
        disp_cols = [c for c in disp_cols if c in similar_props.columns]
        fmt_props = similar_props[disp_cols].copy()
        fmt_props["price"] = fmt_props["price"].apply(lambda x: f"${x:,.0f}")
        fmt_props.columns = [c.replace("_", " ").title() for c in fmt_props.columns]
        st.dataframe(fmt_props, width="stretch", hide_index=True)

        st.markdown("""
        <div class="disclaimer" style="color: #FFFFFF;">
            ⚠️ <b>Disclaimer:</b> This estimate is generated by a Multiple Linear Regression model trained on 2014–2015
            King County, WA sale records. It is not a professional property appraisal. Actual market values depend on
            many factors — including current market conditions, interior finishes, and local demand — that may not be
            captured in this dataset.
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 3 — Market Insights
# ---------------------------------------------------------------------------

def page_insights(df):
    st.markdown('<div class="page-header">📊 Market Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Data-driven analysis of the King County property market.</div>', unsafe_allow_html=True)

    # Filter by city
    all_cities = sorted(df["city"].unique().tolist())
    selected_cities = st.multiselect(
        "Filter by city (leave empty for all)",
        options=all_cities,
        default=[],
        help="Select one or more cities to focus the scatter plot.",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Price by Condition</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.price_by_condition_chart(df), width="stretch")
    with col2:
        st.markdown('<div class="section-header">Price by View Rating</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.price_by_view_chart(df), width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Waterfront Premium</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.waterfront_comparison_chart(df), width="stretch")
    with col4:
        st.markdown('<div class="section-header">Price by Year Built</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.yr_built_vs_price_chart(df), width="stretch")

    st.markdown('<div class="section-header">Living Area vs. Sale Price</div>', unsafe_allow_html=True)
    city_filter = selected_cities if selected_cities else None
    st.plotly_chart(viz.price_vs_sqft_with_city(df, city_filter), width="stretch")

    st.markdown('<div class="section-header">Average Price by City</div>', unsafe_allow_html=True)
    st.plotly_chart(viz.avg_price_by_city_chart(df), width="stretch")

    # Insights summary
    st.markdown('<div class="section-header">Key Observations</div>', unsafe_allow_html=True)
    wf_median = df[df["waterfront"]==1]["price"].median()
    no_wf_median = df[df["waterfront"]==0]["price"].median()
    wf_premium = (wf_median - no_wf_median) / no_wf_median * 100

    best_condition = df.groupby("condition")["price"].mean().idxmax()
    best_view = df.groupby("view")["price"].mean().idxmax()

    col_obs1, col_obs2, col_obs3 = st.columns(3)
    with col_obs1:
        st.markdown(f"""
        <div class="info-box">
            <b>🌊 Waterfront Premium</b><br>
            Waterfront properties have a median price of <b>${wf_median:,.0f}</b>, compared to
            <b>${no_wf_median:,.0f}</b> for non-waterfront — a <b>{wf_premium:.0f}%</b> premium.
        </div>""", unsafe_allow_html=True)
    with col_obs2:
        cond_map = {1:"Poor", 2:"Fair", 3:"Average", 4:"Good", 5:"Excellent"}
        st.markdown(f"""
        <div class="info-box">
            <b>⭐ Condition Impact</b><br>
            Properties rated <b>{cond_map[best_condition]}</b> (condition={best_condition}) command
            the highest average prices. Property condition is a meaningful price driver.
        </div>""", unsafe_allow_html=True)
    with col_obs3:
        view_map_label = {0:"No view", 1:"Fair", 2:"Average", 3:"Good", 4:"Excellent"}
        st.markdown(f"""
        <div class="info-box">
            <b>🌅 View Quality</b><br>
            Properties with an <b>{view_map_label[best_view]}</b> view (view={best_view}) have the
            highest average selling price. Scenic views can significantly boost valuations.
        </div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 4 — Dataset Explorer
# ---------------------------------------------------------------------------

def page_explorer(df):
    st.markdown('<div class="page-header">🗂️ Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Browse, search, and understand the underlying dataset.</div>', unsafe_allow_html=True)

    # Summary row
    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in [
        (c1, f"{len(df):,}", "Rows (cleaned)"),
        (c2, f"{df.shape[1]}", "Columns"),
        (c3, f"{df.isnull().sum().sum()}", "Remaining NaNs"),
        (c4, f"{df.duplicated().sum()}", "Duplicate rows"),
    ]:
        with col:
            st.markdown(f"""<div class="kpi-card">
                <div class="kpi-value">{val}</div>
                <div class="kpi-label">{lbl}</div></div>""", unsafe_allow_html=True)

    st.markdown("")

    # Column info
    st.markdown('<div class="section-header">Column Reference</div>', unsafe_allow_html=True)
    col_info = pd.DataFrame({
        "Column": df.columns.tolist(),
        "Data Type": [str(df[c].dtype) for c in df.columns],
        "Non-Null Count": [df[c].notna().sum() for c in df.columns],
        "Unique Values": [df[c].nunique() for c in df.columns],
        "Sample Values": [str(df[c].dropna().unique()[:3].tolist()) for c in df.columns],
    })
    st.dataframe(col_info, width="stretch", hide_index=True)

    # Descriptive stats
    st.markdown('<div class="section-header">Descriptive Statistics</div>', unsafe_allow_html=True)
    num_df = df.select_dtypes(include=[np.number])
    desc = num_df.describe().T.reset_index()
    desc.columns = ["Feature"] + list(desc.columns[1:])
    for col in desc.columns[1:]:
        desc[col] = desc[col].apply(lambda x: f"{x:,.2f}" if pd.notna(x) else "—")
    st.dataframe(desc, width="stretch", hide_index=True)

    # Data preview with filters
    st.markdown('<div class="section-header">Data Preview & Filter</div>', unsafe_allow_html=True)
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        city_filter_exp = st.multiselect(
            "Filter by City", options=sorted(df["city"].unique().tolist()), default=[]
        )
    with col_f2:
        min_p, max_p = int(df["price"].min()), int(df["price"].max())
        price_range_exp = st.slider(
            "Price Range (USD)",
            min_value=min_p, max_value=min(max_p, 5_000_000),
            value=(min_p, min(max_p, 2_000_000)),
            format="$%d",
        )
    with col_f3:
        bed_filter = st.multiselect(
            "Bedrooms", options=sorted(df["bedrooms"].dropna().astype(int).unique().tolist()), default=[]
        )

    filtered = df.copy()
    if city_filter_exp:
        filtered = filtered[filtered["city"].isin(city_filter_exp)]
    filtered = filtered[filtered["price"].between(price_range_exp[0], price_range_exp[1])]
    if bed_filter:
        filtered = filtered[filtered["bedrooms"].astype(int).isin(bed_filter)]

    st.markdown(f"**{len(filtered):,} records** match your filters.")

    display_cols = ["city", "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
                    "floors", "waterfront", "view", "condition",
                    "yr_built", "was_renovated", "price"]
    display_cols = [c for c in display_cols if c in filtered.columns]
    st.dataframe(filtered[display_cols].head(200), width="stretch", hide_index=True)

    # Download
    st.markdown('<div class="section-header">Download Cleaned Dataset</div>', unsafe_allow_html=True)
    csv_data = filtered[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Data as CSV",
        data=csv_data,
        file_name="estateiq_cleaned_data.csv",
        mime="text/csv",
    )

    # Cleaning notes
    st.markdown('<div class="section-header">Data Cleaning Notes</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
        <b>Steps applied during preprocessing:</b><br>
        1. <b>Dropped columns:</b> <code>date</code>, <code>street</code>, <code>statezip</code>, <code>country</code>
           (identifiers; not used as model features).<br>
        2. <b>Removed 49 rows</b> where <code>price ≤ 0</code> (invalid entries).<br>
        3. <b>Engineered</b> <code>was_renovated</code> (binary: 1 if <code>yr_renovated > 0</code>)
           from the original <code>yr_renovated</code> column, which was then dropped.<br>
        4. <b>Standardised</b> city names (strip whitespace, title-case).<br>
        5. <b>No remaining missing values</b> after the above steps — no imputation was needed at the cleaning stage
           (the pipeline uses median/mode imputation as a safety net during training).<br>
        6. <b>No duplicate rows</b> detected.
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 5 — Model Performance
# ---------------------------------------------------------------------------

def page_performance(pipeline, metrics):
    st.markdown('<div class="page-header">📈 Model Performance</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Evaluation of the Multiple Linear Regression model on a held-out test set.</div>', unsafe_allow_html=True)

    if not metrics:
        st.warning("Metrics not found. Please train the model first.")
        if st.button("Train Model Now"):
            with st.spinner("Training..."):
                train_and_save_model()
            st.success("Model trained. Please reload the page.")
        return

    # Split info
    st.markdown("""
    <div class="info-box">
        <b>Train/Test Split:</b> 80% of cleaned records were used for training, 20% reserved for evaluation.
        No test-set data was seen by the model during training. Random seed = 42.
    </div>
    """, unsafe_allow_html=True)

    # Metric cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-badge">
            <div class="metric-val">{metrics.get('r2_test', 0):.3f}</div>
            <div class="metric-lbl">R² Score (Test)</div>
            <div class="metric-desc">Fraction of price variance explained by the model. 1.0 = perfect.</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-badge">
            <div class="metric-val">${metrics.get('mae_test', 0):,.0f}</div>
            <div class="metric-lbl">MAE (Test)</div>
            <div class="metric-desc">On average, predictions are off by this amount.</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-badge">
            <div class="metric-val">${metrics.get('rmse_test', 0):,.0f}</div>
            <div class="metric-lbl">RMSE (Test)</div>
            <div class="metric-desc">Penalises large errors more than MAE.</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-badge">
            <div class="metric-val">{metrics.get('r2_train', 0):.3f}</div>
            <div class="metric-lbl">R² Score (Train)</div>
            <div class="metric-desc">Model fit on training data. Compare with test R² for overfitting.</div>
        </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="info-box" style="margin-top:16px;">
        <b>Dataset split:</b> {metrics.get('n_train', '?'):,} training samples · {metrics.get('n_test', '?'):,} test samples
        · {metrics.get('n_total', '?'):,} total · Test fraction: {metrics.get('test_size', 0.2)*100:.0f}%
    </div>
    """, unsafe_allow_html=True)

    # Load predictions for charts
    test_preds_df = load_test_predictions()
    if test_preds_df is not None:
        y_actual = test_preds_df["y_actual"].tolist()
        y_predicted = test_preds_df["y_predicted"].tolist()

        st.markdown('<div class="section-header">Actual vs. Predicted Prices</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.actual_vs_predicted_chart(y_actual, y_predicted), width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-header">Residual Distribution</div>', unsafe_allow_html=True)
            st.plotly_chart(viz.residuals_distribution_chart(y_actual, y_predicted), width="stretch")
        with col2:
            st.markdown('<div class="section-header">Residuals vs. Predicted</div>', unsafe_allow_html=True)
            st.plotly_chart(viz.residuals_vs_predicted_chart(y_actual, y_predicted), width="stretch")

    # Metric explanations
    st.markdown('<div class="section-header">Understanding the Metrics</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
        <b>R² (R-squared):</b> Measures how much of the variation in property prices is explained by the model features.
        An R² of 0.65 means the model accounts for 65% of the price variation. It is <em>not</em> a percentage accuracy.
        Even a high R² does not guarantee accurate predictions for every individual property.<br><br>

        <b>MAE (Mean Absolute Error):</b> The average absolute difference between predicted and actual prices.
        For example, MAE = $150,000 means predictions are typically off by about $150,000 in either direction.<br><br>

        <b>RMSE (Root Mean Squared Error):</b> Similar to MAE but penalises larger errors more heavily.
        If RMSE >> MAE, the model makes some very large errors on extreme-value properties.<br><br>

        <b>Train vs. Test R²:</b> A large gap between training R² and test R² indicates overfitting.
        Linear regression models typically show smaller gaps than more complex models.
    </div>
    """, unsafe_allow_html=True)

    # Retrain option
    st.markdown("---")
    if st.button("🔄 Retrain Model (force rebuild)"):
        for f in [MODEL_PATH, METRICS_PATH]:
            if os.path.exists(f):
                os.remove(f)
        with st.spinner("Retraining model..."):
            train_and_save_model()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success("Model retrained successfully. Please reload the page.")


# ---------------------------------------------------------------------------
# Page 6 — About the Model
# ---------------------------------------------------------------------------

def page_about(metrics):
    st.markdown('<div class="page-header">📖 About the Model</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">A plain-English explanation of how EstateIQ makes its predictions.</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">What is Multiple Linear Regression?</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
        <b>Multiple Linear Regression (MLR)</b> is a statistical method that learns the relationship between
        a set of input features (like area, bedrooms, and location) and a numerical target (the sale price).<br><br>

        Once trained, the model can estimate the price for any new property by multiplying each feature
        by a learned coefficient and adding them all together:
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="prediction-card" style="text-align:left; padding:20px 28px;">
        <div style="font-family:monospace; font-size:14px; color:#2DD4BF; line-height:2;">
            Price = <span style="color:#F8FAFC">Intercept</span><br>
            &nbsp;&nbsp;+ (<span style="color:white">β₁</span> × sqft_living)<br>
            &nbsp;&nbsp;+ (<span style="color:#3B82F6">β₂</span> × bedrooms)<br>
            &nbsp;&nbsp;+ (<span style="color:#3B82F6">β₃</span> × bathrooms)<br>
            &nbsp;&nbsp;+ (<span style="color:#3B82F6">β₄</span> × yr_built)<br>
            &nbsp;&nbsp;+ (<span style="color:#3B82F6">β₅</span> × view)<span style="color:#64748B"> … and so on for each feature</span><br>
            &nbsp;&nbsp;+ (<span style="color:#6366F1">γ₁</span> × city_Seattle) + (<span style="color:#6366F1">γ₂</span> × city_Bellevue) <span style="color:#64748B">… (one-hot encoded)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Features Used</div>', unsafe_allow_html=True)
    feature_table = pd.DataFrame({
        "Feature": ["sqft_living", "sqft_lot", "bedrooms", "bathrooms", "floors",
                    "waterfront", "view", "condition", "sqft_above", "sqft_basement",
                    "yr_built", "was_renovated", "city"],
        "Type": ["Numerical"]*12 + ["Categorical"],
        "Description": [
            "Interior living area (sq ft) — strongest price driver",
            "Total lot / land area (sq ft)",
            "Number of bedrooms",
            "Number of bathrooms (can be fractional)",
            "Number of floors",
            "1 = has water frontage, 0 = does not",
            "View quality rating (0 = none, 4 = excellent)",
            "Overall property condition (1 = poor, 5 = excellent)",
            "Above-grade living area (sq ft)",
            "Finished basement area (sq ft)",
            "Original construction year",
            "1 = renovated at some point, 0 = never (engineered from yr_renovated)",
            "City / area name (one-hot encoded into binary columns)",
        ],
    })
    st.dataframe(feature_table, width="stretch", hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Training vs. Testing</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
            The dataset was split <b>80% training / 20% test</b> <em>before</em> any preprocessing was fitted.
            This prevents the model from "seeing" the test data, giving honest evaluation results.<br><br>
            The Scikit-learn <code>Pipeline</code> ensures that scaling and encoding parameters
            are learned only from training data and applied consistently to new inputs — preventing data leakage.
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-header">Categorical Encoding</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
            The <b>city</b> column cannot be fed as raw text into a linear model.
            It is encoded using <b>One-Hot Encoding</b> (OHE), which creates one binary column per city.
            For example, a Seattle property gets <code>city_Seattle = 1</code> and all other city columns = 0.<br><br>
            The pipeline uses <code>handle_unknown="ignore"</code> so that if a previously unseen city name
            is entered, all its city columns default to 0 — preventing crashes.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Limitations</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
        <b>What Linear Regression cannot do well:</b><br>
        • It assumes a straight-line (linear) relationship between each feature and price, which is rarely perfect
          in reality.<br>
        • It cannot capture non-linear effects, interaction effects (e.g., "waterfront + excellent view = extra premium"),
          or complex neighbourhood micro-trends.<br>
        • The dataset covers 2014–2015 King County sales. Prices in 2025 will differ substantially.<br>
        • Very high-value properties (>$3M) are rare in the dataset, making predictions less reliable for them.<br>
        • Interior finishes, renovation quality, school districts, proximity to amenities, and current interest rates
          are not in the dataset and heavily affect real-world prices.
    </div>
    """, unsafe_allow_html=True)

    # Responsible use disclaimer
    st.markdown("""
    <div class="disclaimer" style="font-size:13px; color:#64748B;">
        <b>Responsible Use Notice</b><br>
        EstateIQ is an educational demonstration of applied machine learning in a real-estate context.
        Predictions are estimates from a simple linear model and should <em>not</em> be used as the basis
        for any financial, investment, purchase, or valuation decision. For official property valuations,
        consult a licensed appraiser or real estate professional.
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main entry-point
# ---------------------------------------------------------------------------

def main():
    render_sidebar()

    # Load data and model (cached — no retraining on each interaction)
    with st.spinner("Loading data..."):
        df = load_clean_data()
    stats = get_dataset_stats(df)

    # Train model if not already saved
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Training ML model for the first time… this may take a moment."):
            train_and_save_model()
        st.cache_resource.clear()

    with st.spinner("Loading model..."):
        pipeline = load_trained_model()

    metrics = load_metrics()

    # Ensure pipeline has feature_names_in_ for the prediction helper
    if not hasattr(pipeline, "feature_names_in_"):
        available_features = [f for f in ALL_FEATURES if f in df.columns]
        pipeline.feature_names_in_ = available_features

    # Render the selected page
    page = st.session_state.get("page", "Dashboard")

    if page == "Dashboard":
        page_dashboard(df, stats)
    elif page == "Predict":
        page_predict(df, stats, pipeline)
    elif page == "Insights":
        page_insights(df)
    elif page == "Explorer":
        page_explorer(df)
    elif page == "Performance":
        page_performance(pipeline, metrics)
    elif page == "About":
        page_about(metrics)


if __name__ == "__main__":
    main()
