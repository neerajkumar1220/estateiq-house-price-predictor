"""
visualizations.py
-----------------
All Plotly chart-building functions for the EstateIQ application.
Returns Plotly Figure objects ready for st.plotly_chart().
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Design tokens — consistent with the app's deep navy / muted blue palette
# ---------------------------------------------------------------------------
NAVY = "#0F1B2D"
NAVY_LIGHT = "#162236"
BLUE_MID = "#1E3A5F"
TEAL = "#2DD4BF"
TEAL_LIGHT = "#99F6E4"
WHITE = "#F8FAFC"
MUTED = "#94A3B8"
ACCENT = "#3B82F6"
ACCENT2 = "#6366F1"
GRID_COLOR = "#1E3A5F"

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=NAVY_LIGHT,
    plot_bgcolor=NAVY_LIGHT,
    font=dict(family="Inter, Segoe UI, sans-serif", color=WHITE, size=13),
    margin=dict(l=40, r=30, t=50, b=40),
    xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
)


def _apply_layout(fig, title: str = "", height: int = 420):
    fig.update_layout(title=dict(text=title, font=dict(size=16, color=WHITE)),
                      height=height, **LAYOUT_DEFAULTS)
    return fig


# ---------------------------------------------------------------------------
# Dashboard charts
# ---------------------------------------------------------------------------

def price_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Histogram of property prices with KDE-like overlay."""
    fig = px.histogram(
        df, x="price",
        nbins=60,
        color_discrete_sequence=[TEAL],
        labels={"price": "Sale Price (USD)"},
        opacity=0.85,
    )
    median_price = df["price"].median()
    fig.add_vline(x=median_price, line_dash="dash", line_color=ACCENT,
                  annotation_text=f"Median: ${median_price:,.0f}",
                  annotation_font_color=ACCENT)
    fig.update_traces(marker_line_width=0)
    _apply_layout(fig, "Price Distribution", height=380)
    fig.update_layout(showlegend=False,
                      xaxis_title="Sale Price (USD)",
                      yaxis_title="Number of Properties")
    return fig


def sqft_vs_price_chart(df: pd.DataFrame) -> go.Figure:
    """Scatter plot: sqft_living vs price, coloured by bedrooms."""
    sample = df.sample(min(2000, len(df)), random_state=42)
    fig = px.scatter(
        sample,
        x="sqft_living", y="price",
        color="bedrooms",
        color_continuous_scale="Teal",
        labels={"sqft_living": "Living Area (sq ft)", "price": "Sale Price (USD)", "bedrooms": "Beds"},
        opacity=0.65,
        size_max=8,
    )
    _apply_layout(fig, "Living Area vs. Sale Price", height=420)
    fig.update_layout(coloraxis_colorbar=dict(tickfont=dict(color=WHITE)))
    return fig


def avg_price_by_city_chart(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart: average price per city (top 15)."""
    city_avg = (
        df.groupby("city")["price"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "avg_price", "count": "listings"})
    )
    city_avg = city_avg[city_avg["listings"] >= 10].nlargest(15, "avg_price")
    city_avg = city_avg.sort_values("avg_price")

    fig = go.Figure(go.Bar(
        x=city_avg["avg_price"],
        y=city_avg["city"],
        orientation="h",
        marker=dict(
            color=city_avg["avg_price"],
            colorscale=[[0, BLUE_MID], [1, TEAL]],
            showscale=False,
        ),
        text=[f"${v:,.0f}" for v in city_avg["avg_price"]],
        textposition="auto",
        textfont=dict(color=WHITE, size=11),
    ))
    _apply_layout(fig, "Avg. Sale Price by City (Top 15, ≥10 listings)", height=460)
    fig.update_layout(xaxis_title="Average Sale Price (USD)", yaxis_title="")
    return fig


def bedrooms_vs_price_chart(df: pd.DataFrame) -> go.Figure:
    """Box plot: number of bedrooms vs price."""
    df_filtered = df[df["bedrooms"].between(1, 8)].copy()
    df_filtered["bedrooms_int"] = df_filtered["bedrooms"].astype(int).astype(str) + " bed"

    order = [f"{i} bed" for i in range(1, 9) if f"{i} bed" in df_filtered["bedrooms_int"].values]

    fig = px.box(
        df_filtered, x="bedrooms_int", y="price",
        category_orders={"bedrooms_int": order},
        color_discrete_sequence=[TEAL],
        labels={"bedrooms_int": "Bedrooms", "price": "Sale Price (USD)"},
    )
    _apply_layout(fig, "Price Distribution by Bedroom Count", height=400)
    fig.update_traces(marker_color=TEAL, line_color=WHITE)
    return fig


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap of correlations between numerical features and price."""
    num_cols = [
        "price", "sqft_living", "sqft_above", "sqft_basement",
        "bedrooms", "bathrooms", "floors", "condition",
        "view", "waterfront", "yr_built", "was_renovated",
    ]
    num_cols = [c for c in num_cols if c in df.columns]
    corr = df[num_cols].corr()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale=[[0, BLUE_MID], [0.5, "#2C4F7C"], [1, TEAL]],
        zmin=-1, zmax=1,
        text=[[f"{v:.2f}" for v in row] for row in corr.values],
        texttemplate="%{text}",
        textfont=dict(size=10, color=WHITE),
        hovertemplate="%{x} × %{y}: %{z:.2f}<extra></extra>",
        colorbar=dict(tickfont=dict(color=WHITE)),
    ))
    _apply_layout(fig, "Feature Correlation Heatmap", height=480)
    fig.update_layout(xaxis=dict(tickangle=-30))
    return fig


# ---------------------------------------------------------------------------
# Prediction page charts
# ---------------------------------------------------------------------------

def prediction_gauge(predicted: float, median: float) -> go.Figure:
    """Gauge chart showing predicted price relative to dataset median."""
    max_val = max(predicted, median) * 2.2
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=predicted,
        delta={"reference": median, "valueformat": "$,.0f",
               "font": {"size": 16, "color": WHITE}},
        number={"prefix": "$", "valueformat": ",.0f",
                "font": {"size": 28, "color": TEAL}},
        gauge={
            "axis": {"range": [0, max_val], "tickformat": "$,.0f",
                     "tickfont": {"color": MUTED, "size": 10}},
            "bar": {"color": TEAL, "thickness": 0.3},
            "bgcolor": NAVY,
            "bordercolor": BLUE_MID,
            "steps": [
                {"range": [0, median * 0.75], "color": "#1a2e45"},
                {"range": [median * 0.75, median * 1.25], "color": "#1e3a5f"},
                {"range": [median * 1.25, max_val], "color": "#243b55"},
            ],
            "threshold": {
                "line": {"color": ACCENT, "width": 3},
                "thickness": 0.8,
                "value": median,
            },
        },
        title={"text": "Estimated Value vs. Median Price", "font": {"color": WHITE, "size": 13}},
    ))
    fig.update_layout(paper_bgcolor=NAVY_LIGHT, height=260,
                      margin=dict(l=20, r=20, t=40, b=20),
                      font=dict(family="Inter, Segoe UI, sans-serif"))
    return fig


def price_distribution_with_prediction(df: pd.DataFrame, predicted: float) -> go.Figure:
    """Price distribution histogram with the predicted price highlighted."""
    fig = px.histogram(
        df, x="price", nbins=60,
        color_discrete_sequence=[BLUE_MID],
        opacity=0.8,
        labels={"price": "Sale Price (USD)"},
    )
    fig.add_vline(x=df["price"].median(), line_dash="dash", line_color=MUTED,
                  annotation_text="Dataset Median",
                  annotation_font_color=MUTED,
                  annotation_position="top right")
    fig.add_vline(x=predicted, line_dash="solid", line_color=TEAL,
                  line_width=3,
                  annotation_text=f"Your Estimate: ${predicted:,.0f}",
                  annotation_font_color=TEAL,
                  annotation_position="top left")
    fig.update_traces(marker_line_width=0)
    _apply_layout(fig, "Where Your Property Sits in the Market", height=360)
    fig.update_layout(showlegend=False,
                      xaxis_title="Sale Price (USD)", yaxis_title="Properties")
    return fig


# ---------------------------------------------------------------------------
# Market Insights charts
# ---------------------------------------------------------------------------

def price_by_condition_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart: average price by condition rating."""
    cond_labels = {1: "Poor", 2: "Fair", 3: "Average", 4: "Good", 5: "Excellent"}
    grp = df.groupby("condition")["price"].mean().reset_index()
    grp["condition_label"] = grp["condition"].map(cond_labels)

    fig = go.Figure(go.Bar(
        x=grp["condition_label"],
        y=grp["price"],
        marker=dict(color=[TEAL if c == grp["price"].idxmax() else BLUE_MID
                           for c in grp.index]),
        text=[f"${v:,.0f}" for v in grp["price"]],
        textposition="outside",
        textfont=dict(color=WHITE, size=11),
    ))
    _apply_layout(fig, "Avg. Sale Price by Property Condition", height=380)
    fig.update_layout(xaxis_title="Condition", yaxis_title="Avg. Sale Price (USD)")
    return fig


def price_by_view_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart: average price by view rating."""
    view_labels = {0: "No View", 1: "Fair", 2: "Average", 3: "Good", 4: "Excellent"}
    grp = df.groupby("view")["price"].mean().reset_index()
    grp["view_label"] = grp["view"].map(view_labels)

    fig = go.Figure(go.Bar(
        x=grp["view_label"],
        y=grp["price"],
        marker=dict(color=[TEAL if c == grp["price"].idxmax() else ACCENT2
                           for c in grp.index]),
        text=[f"${v:,.0f}" for v in grp["price"]],
        textposition="outside",
        textfont=dict(color=WHITE, size=11),
    ))
    _apply_layout(fig, "Avg. Sale Price by View Rating", height=360)
    fig.update_layout(xaxis_title="View Rating", yaxis_title="Avg. Sale Price (USD)")
    return fig


def waterfront_comparison_chart(df: pd.DataFrame) -> go.Figure:
    """Grouped comparison: waterfront vs non-waterfront prices."""
    wf = df.groupby("waterfront")["price"].median().reset_index()
    wf["label"] = wf["waterfront"].map({0: "No Waterfront", 1: "Waterfront"})

    fig = go.Figure(go.Bar(
        x=wf["label"],
        y=wf["price"],
        marker_color=[BLUE_MID, TEAL],
        text=[f"${v:,.0f}" for v in wf["price"]],
        textposition="outside",
        textfont=dict(color=WHITE, size=13),
        width=0.35,
    ))
    _apply_layout(fig, "Median Price: Waterfront vs Non-Waterfront", height=360)
    fig.update_layout(xaxis_title="", yaxis_title="Median Sale Price (USD)")
    return fig


def yr_built_vs_price_chart(df: pd.DataFrame) -> go.Figure:
    """Scatter: year built vs price with trend."""
    decade_df = df.copy()
    decade_df["decade"] = (decade_df["yr_built"] // 10 * 10).astype(str) + "s"
    grp = decade_df.groupby("yr_built")["price"].mean().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=grp["yr_built"], y=grp["price"],
        mode="lines+markers",
        line=dict(color=TEAL, width=2),
        marker=dict(size=5, color=TEAL),
        name="Avg Price",
    ))
    _apply_layout(fig, "Avg. Sale Price by Year Built", height=360)
    fig.update_layout(xaxis_title="Year Built", yaxis_title="Avg. Sale Price (USD)")
    return fig


def price_vs_sqft_with_city(df: pd.DataFrame, city_filter: list = None) -> go.Figure:
    """Scatter: sqft_living vs price, optional city filter."""
    plot_df = df.copy()
    if city_filter:
        plot_df = plot_df[plot_df["city"].isin(city_filter)]
    sample = plot_df.sample(min(2000, len(plot_df)), random_state=1)

    fig = px.scatter(
        sample, x="sqft_living", y="price",
        color="city" if len(sample["city"].unique()) <= 15 else None,
        opacity=0.6,
        labels={"sqft_living": "Living Area (sq ft)", "price": "Sale Price (USD)", "city": "City"},
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    _apply_layout(fig, "Living Area vs. Sale Price", height=420)
    return fig


# ---------------------------------------------------------------------------
# Model Performance charts
# ---------------------------------------------------------------------------

def actual_vs_predicted_chart(y_actual, y_pred) -> go.Figure:
    """Scatter plot of actual vs predicted prices with a perfect-fit line."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_actual, y=y_pred,
        mode="markers",
        marker=dict(color=TEAL, opacity=0.5, size=5),
        name="Properties",
    ))
    min_val = min(min(y_actual), min(y_pred))
    max_val = max(max(y_actual), max(y_pred))
    fig.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        mode="lines",
        line=dict(color=ACCENT, width=2, dash="dash"),
        name="Perfect Fit",
    ))
    _apply_layout(fig, "Actual vs. Predicted Sale Price", height=460)
    fig.update_layout(
        xaxis_title="Actual Price (USD)",
        yaxis_title="Predicted Price (USD)",
        legend=dict(font=dict(color=WHITE)),
    )
    return fig


def residuals_distribution_chart(y_actual, y_pred) -> go.Figure:
    """Histogram of residuals (actual - predicted)."""
    residuals = np.array(y_actual) - np.array(y_pred)
    fig = px.histogram(
        x=residuals, nbins=60,
        color_discrete_sequence=[ACCENT2],
        opacity=0.85,
        labels={"x": "Residual (USD)"},
    )
    fig.add_vline(x=0, line_dash="dash", line_color=TEAL)
    fig.update_traces(marker_line_width=0)
    _apply_layout(fig, "Residual Distribution", height=360)
    fig.update_layout(xaxis_title="Residual (Actual - Predicted, USD)",
                      yaxis_title="Count", showlegend=False)
    return fig


def residuals_vs_predicted_chart(y_actual, y_pred) -> go.Figure:
    """Scatter plot of residuals vs predicted values."""
    residuals = np.array(y_actual) - np.array(y_pred)
    fig = go.Figure(go.Scatter(
        x=y_pred, y=residuals,
        mode="markers",
        marker=dict(color=ACCENT2, opacity=0.5, size=4),
    ))
    fig.add_hline(y=0, line_dash="dash", line_color=TEAL)
    _apply_layout(fig, "Residuals vs. Predicted Price", height=380)
    fig.update_layout(xaxis_title="Predicted Price (USD)",
                      yaxis_title="Residual (USD)")
    return fig
