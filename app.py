
from pathlib import Path
import html
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Shopper Spectrum | Customer Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE = Path(__file__).resolve().parent

DATA_FILE = BASE / "data" / "online_retail.csv"
MODEL_DIR = BASE / "models"

KMEANS_PATH = MODEL_DIR / "kmeans_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
RECOMMENDATION_PATH = MODEL_DIR / "recommendation_model.pkl"
MATRIX_PATH = MODEL_DIR / "product_customer_matrix.pkl"


# ============================================================
# 3. PROJECT CONFIGURATION
# ============================================================

SEGMENT_MAPPING = {
    0: "High-Value",
    1: "At-Risk",
    2: "Occasional",
    3: "Regular",
}

SEGMENT_ORDER = [
    "High-Value",
    "Regular",
    "Occasional",
    "At-Risk",
]

SEGMENT_COLORS = {
    "High-Value": "#B8A7FF",
    "Regular": "#55D6BE",
    "Occasional": "#F3BD69",
    "At-Risk": "#F08091",
}

BACKGROUND = "#0B0F17"
SURFACE = "#121925"
SURFACE_LIGHT = "#182231"
BORDER = "#29364B"
TEXT = "#F0F2FA"
MUTED = "#929DB2"
PURPLE = "#B8A7FF"
TEAL = "#55D6BE"
GOLD = "#F3BD69"
CORAL = "#F08091"


# ============================================================
# 4. DARK PREMIUM THEME
# ============================================================

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap'
    );

    :root {
        --bg: #0B0F17;
        --surface: #121925;
        --surface-light: #182231;
        --border: #29364B;
        --text: #F0F2FA;
        --muted: #929DB2;
        --purple: #B8A7FF;
        --teal: #55D6BE;
        --gold: #F3BD69;
        --coral: #F08091;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                ellipse at 10% 0%,
                rgba(117, 91, 205, 0.12),
                transparent 35%
            ),
            radial-gradient(
                ellipse at 95% 10%,
                rgba(54, 173, 157, 0.07),
                transparent 32%
            ),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(11, 15, 23, 0.88);
    }

    [data-testid="stSidebar"] {
        background: #0E1420;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.4rem;
    }

    [data-testid="stSidebar"] .stRadio label {
        color: #C7CDDA !important;
        font-weight: 600;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 5px 0 22px 0;
    }

    .brand-icon {
        width: 44px;
        height: 44px;
        border-radius: 13px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: linear-gradient(135deg, #B8A7FF, #8172D8);
        color: #151323;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 23px;
        font-weight: 800;
    }

    .brand-name {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 16px;
        font-weight: 700;
        color: #F5F3FF;
        letter-spacing: 0.3px;
    }

    .brand-caption {
        font-size: 10px;
        color: var(--muted);
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-top: 3px;
    }

    .page-eyebrow {
        color: var(--teal);
        text-transform: uppercase;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 9px;
    }

    .page-title {
        font-family: 'Space Grotesk', sans-serif;
        color: #F4F1FF;
        font-size: clamp(29px, 4vw, 39px);
        font-weight: 700;
        letter-spacing: -1.4px;
        line-height: 1.15;
        margin: 0 0 9px 0;
    }

    .page-subtitle {
        color: var(--muted);
        font-size: 13px;
        line-height: 1.7;
        margin-bottom: 24px;
    }

    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 18px;
        color: #F0F2FA;
        font-weight: 600;
        margin: 15px 0 13px 0;
    }

    .metric-card {
        background: linear-gradient(145deg, #192536, #121925);
        border: 1px solid #29364B;
        border-radius: 16px;
        padding: 19px;
        min-height: 125px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.13);
    }

    .metric-label {
        color: #9CA8BC;
        font-size: 10px;
        text-transform: uppercase;
        font-weight: 800;
        letter-spacing: 1.2px;
    }

    .metric-value {
        color: #F5F3FF;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 28px;
        font-weight: 700;
        margin-top: 13px;
        line-height: 1.1;
    }

    .metric-note {
        color: #77849B;
        font-size: 10px;
        margin-top: 8px;
    }

    .panel {
        background: #121925;
        border: 1px solid #263247;
        border-radius: 16px;
        padding: 19px;
        margin-bottom: 15px;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: rgba(85, 214, 190, 0.10);
        border: 1px solid rgba(85, 214, 190, 0.27);
        color: #72E3CC;
        border-radius: 30px;
        padding: 6px 11px;
        font-size: 9px;
        font-weight: 800;
        letter-spacing: 1px;
    }

    .status-dot {
        height: 7px;
        width: 7px;
        background: #55D6BE;
        border-radius: 50%;
        box-shadow: 0 0 9px #55D6BE;
    }

    .segment-card {
        background: #172131;
        border: 1px solid #29364B;
        border-radius: 14px;
        padding: 17px;
        min-height: 112px;
        margin-bottom: 12px;
    }

    .segment-name {
        font-size: 14px;
        font-weight: 700;
        color: #F3F2FA;
        margin-bottom: 8px;
    }

    .segment-description {
        font-size: 11px;
        color: #9CA8BC;
        line-height: 1.65;
    }

    .result-card {
        background: linear-gradient(135deg, #242044, #172131);
        border: 1px solid rgba(184, 167, 255, 0.38);
        border-radius: 17px;
        padding: 22px;
        margin-top: 18px;
    }

    .result-label {
        color: #B8A7FF;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.5px;
    }

    .result-value {
        color: #FFFFFF;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 27px;
        font-weight: 700;
        margin: 9px 0;
    }

    .recommendation-card {
        background: #172131;
        border: 1px solid #2B3950;
        border-radius: 13px;
        padding: 15px 17px;
        margin-bottom: 10px;
    }

    .recommendation-rank {
        color: #B8A7FF;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1px;
    }

    .recommendation-name {
        color: #F0F2FA;
        font-size: 13px;
        font-weight: 600;
        margin-top: 6px;
        overflow-wrap: anywhere;
    }

    .recommendation-score {
        color: #55D6BE;
        font-size: 11px;
        margin-top: 7px;
    }

    .info-card {
        background: #172131;
        border: 1px solid #29364B;
        border-radius: 14px;
        padding: 17px;
        min-height: 110px;
        margin-bottom: 12px;
    }

    .info-card h4 {
        color: #DCD5FF;
        font-size: 13px;
        margin: 0 0 8px 0;
    }

    .info-card p {
        color: #9CA8BC;
        font-size: 11px;
        line-height: 1.65;
        margin: 0;
    }

    .footer {
        border-top: 1px solid #263247;
        margin-top: 38px;
        padding-top: 17px;
        color: #748198;
        text-align: center;
        font-size: 10px;
        letter-spacing: 0.4px;
    }

    div[data-testid="stMetric"] {
        background: #172131;
        border: 1px solid #29364B;
        border-radius: 13px;
        padding: 14px;
    }

    div[data-testid="stMetricLabel"] {
        color: #A7B0C1;
    }

    div[data-testid="stMetricValue"] {
        color: #F4F1FF;
    }

    .stButton > button {
        background: linear-gradient(135deg, #B8A7FF, #9383E9);
        color: #151323;
        border: none;
        border-radius: 10px;
        min-height: 43px;
        font-weight: 800;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        border: none;
        color: #10101A;
        box-shadow: 0 5px 20px rgba(184, 167, 255, 0.25);
        transform: translateY(-1px);
    }

    .stButton > button:disabled {
        background: #30394A;
        color: #8290A6;
    }

    .stDownloadButton > button {
        background: #1B2938;
        color: #D9E2F0;
        border: 1px solid #35445C;
        border-radius: 10px;
        font-weight: 700;
    }

    .stTextInput input,
    .stNumberInput input,
    div[data-baseweb="select"] > div {
        background: #172131 !important;
        color: #F0F2FA !important;
        border-color: #35445C !important;
        border-radius: 9px !important;
    }

    label, .stMarkdown p {
        color: #C6CDDA;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #29364B;
        border-radius: 11px;
        overflow: hidden;
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    @media (max-width: 700px) {
        .page-title {font-size: 29px;}
        .metric-value {font-size: 24px;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 5. DATA LOADING
# ============================================================

@st.cache_data
def load_clean_data():

    df = pd.read_csv(DATA_FILE)

    df = df.drop_duplicates()

    df = df.dropna(
        subset=["CustomerID", "Description"]
    )

    df = df[
        ~df["InvoiceNo"].astype(str).str.startswith("C")
    ]

    df = df[
        (df["Quantity"] > 0) &
        (df["UnitPrice"] > 0)
    ].copy()

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"]
    )

    df["CustomerID"] = df["CustomerID"].astype(int)

    df["TotalPrice"] = (
        df["Quantity"] * df["UnitPrice"]
    )

    df["Month"] = (
        df["InvoiceDate"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    return df


@st.cache_resource
def load_models():

    return {
        "kmeans": joblib.load(KMEANS_PATH),
        "scaler": joblib.load(SCALER_PATH),
        "rec_model": joblib.load(RECOMMENDATION_PATH),
        "matrix": joblib.load(MATRIX_PATH),
    }


# ============================================================
# 6. RFM AND MODEL FUNCTIONS
# ============================================================

@st.cache_data
def build_rfm(df):

    reference_date = (
        df["InvoiceDate"].max() +
        pd.Timedelta(days=1)
    )

    rfm = df.groupby("CustomerID").agg(
        Recency=(
            "InvoiceDate",
            lambda x: (reference_date - x.max()).days,
        ),
        Frequency=(
            "InvoiceNo",
            "nunique",
        ),
        Monetary=(
            "TotalPrice",
            "sum",
        ),
    )

    return rfm


def log_scale(rfm_values, scaler):

    logged = np.log1p(
        rfm_values[
            ["Recency", "Frequency", "Monetary"]
        ]
    )

    scaled = scaler.transform(logged)

    return pd.DataFrame(
        scaled,
        columns=logged.columns,
        index=logged.index,
    )


def recommend_products(product_name, matrix, model, n=5):

    idx = matrix.index.get_loc(product_name)

    number_to_fetch = min(n + 1, len(matrix))

    distances, indices = model.kneighbors(
        matrix.iloc[[idx]],
        n_neighbors=number_to_fetch,
    )

    rows = []

    for distance, product_index in zip(
        distances[0],
        indices[0],
    ):

        if product_index != idx:

            rows.append(
                (
                    matrix.index[product_index],
                    round(float(1 - distance), 4),
                )
            )

        if len(rows) == n:
            break

    return rows


# ============================================================
# 7. CLUSTER EVALUATION
# ============================================================

@st.cache_data
def calculate_cluster_scores(rfm_scaled):

    rows = []

    for k in range(2, 11):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
        )

        labels = model.fit_predict(rfm_scaled)

        # Use a reproducible sample for faster silhouette calculation.
        score = silhouette_score(
            rfm_scaled,
            labels,
            sample_size=min(3000, len(rfm_scaled)),
            random_state=42,
        )

        rows.append(
            {
                "k": k,
                "Inertia": model.inertia_,
                "Silhouette": score,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 8. CHART STYLING
# ============================================================

def style_chart(fig, height=None):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#C6CDDA",
            size=11,
        ),
        title_font=dict(
            family="Space Grotesk",
            size=17,
            color="#F0F2FA",
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#C6CDDA"),
        ),
        margin=dict(
            l=15,
            r=15,
            t=55,
            b=15,
        ),
        hoverlabel=dict(
            bgcolor="#202B3C",
            bordercolor="#45536B",
            font=dict(color="#FFFFFF"),
        ),
    )

    fig.update_xaxes(
        gridcolor="#273247",
        zerolinecolor="#273247",
        linecolor="#273247",
    )

    fig.update_yaxes(
        gridcolor="#273247",
        zerolinecolor="#273247",
        linecolor="#273247",
    )

    if height:
        fig.update_layout(height=height)

    return fig


def page_header(eyebrow, title, subtitle):

    st.markdown(
        f"""
        <div class="page-eyebrow">{eyebrow}</div>
        <div class="page-title">{title}</div>
        <div class="page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, note, icon):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                {icon} &nbsp; {label}
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 9. CHECK REQUIRED FILES
# ============================================================

required_files = [
    DATA_FILE,
    KMEANS_PATH,
    SCALER_PATH,
    RECOMMENDATION_PATH,
    MATRIX_PATH,
]

missing_files = [
    path.name
    for path in required_files
    if not path.exists()
]

if missing_files:

    st.error(
        "Some required project files are missing: "
        + ", ".join(missing_files)
    )

    st.info(
        "Check that online_retail.csv is inside data/ "
        "and all four saved .pkl files are inside models/."
    )

    st.stop()


# ============================================================
# 10. LOAD PROJECT DATA AND MODELS
# ============================================================

try:

    with st.spinner("Loading customer data and trained models..."):

        df = load_clean_data()

        models = load_models()

        scaler = models["scaler"]
        kmeans = models["kmeans"]

        matrix = models["matrix"]
        rec_model = models["rec_model"]

        rfm = build_rfm(df)

        # Apply the same log transformation and fitted scaler.
        rfm_scaled = log_scale(rfm, scaler)

        # Use the saved K-Means model for customer assignments.
        rfm["Cluster"] = kmeans.predict(rfm_scaled)

        rfm["Segment"] = rfm["Cluster"].map(
            SEGMENT_MAPPING
        )

        if rfm["Segment"].isna().any():
            raise ValueError(
                "Some cluster IDs are missing from SEGMENT_MAPPING. "
                "Check the mapping against your notebook."
            )

except Exception as error:

    st.error("The application could not load the project data or models.")

    st.code(str(error))

    st.stop()


# ============================================================
# 11. PREPARE SHARED ANALYTICS
# ============================================================

segment_counts = (
    rfm["Segment"]
    .value_counts()
    .reindex(SEGMENT_ORDER, fill_value=0)
    .reset_index()
)

segment_counts.columns = [
    "Segment",
    "Customers",
]

segment_revenue = (
    rfm.groupby("Segment")["Monetary"]
    .sum()
    .reindex(SEGMENT_ORDER, fill_value=0)
    .reset_index()
)

segment_revenue.columns = [
    "Segment",
    "Revenue",
]

segment_profile = (
    rfm.groupby("Segment")
    .agg(
        Customers=("Recency", "size"),
        Recency=("Recency", "mean"),
        Frequency=("Frequency", "mean"),
        Monetary=("Monetary", "mean"),
    )
    .reindex(SEGMENT_ORDER)
    .round(2)
)

total_customers = df["CustomerID"].nunique()
total_invoices = df["InvoiceNo"].nunique()
total_products = df["Description"].nunique()
total_revenue = df["TotalPrice"].sum()


# ============================================================
# 12. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">S</div>
            <div>
                <div class="brand-name">SHOPPER SPECTRUM</div>
                <div class="brand-caption">Customer Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="status-pill">
            <span class="status-dot"></span>
            MODELS LOADED
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown(
        "##### NAVIGATION"
    )

    page = st.radio(
        "Navigate",
        [
            "Overview",
            "EDA",
            "Clustering",
            "Predict Segment",
            "Recommend Products",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="color:#929DB2;font-size:11px;line-height:1.9;">
            <b style="color:#D9D5F5;">SHOPPER SPECTRUM</b><br>
            E-commerce analytics platform<br><br>
            Python · Scikit-learn · Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if page == "Overview":

    page_header(
        "DASHBOARD / OVERVIEW",
        "Customer Intelligence",
        "Understand customer behaviour, discover valuable segments, "
        "and explore purchasing patterns.",
    )

    st.markdown(
        """
        <div class="status-pill">
            <span class="status-dot"></span>
            ANALYTICS DASHBOARD
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "CUSTOMERS",
            f"{total_customers:,}",
            "Unique customers analysed",
            "◉",
        )

    with c2:
        metric_card(
            "INVOICES",
            f"{total_invoices:,}",
            "Valid purchase transactions",
            "▤",
        )

    with c3:
        metric_card(
            "PRODUCTS",
            f"{total_products:,}",
            "Unique product descriptions",
            "◇",
        )

    with c4:
        metric_card(
            "REVENUE",
            f"{total_revenue:,.0f}",
            "Total cleaned transaction revenue",
            "↗",
        )

    st.write("")

    st.markdown(
        '<div class="section-title">Customer segment analysis</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    # CUSTOMER SEGMENT DISTRIBUTION

    with left:

        fig = px.pie(
            segment_counts,
            names="Segment",
            values="Customers",
            hole=0.62,
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={
                "Segment": SEGMENT_ORDER,
            },
            title="Customers by segment",
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent",
            marker=dict(
                line=dict(
                    color="#121925",
                    width=3,
                )
            ),
        )

        fig.update_layout(
            annotations=[
                dict(
                    text=(
                        f"<b>{total_customers:,}</b>"
                        "<br><span style='font-size:10px'>CUSTOMERS</span>"
                    ),
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(
                        color="#F0F2FA",
                        size=18,
                    ),
                )
            ]
        )

        st.plotly_chart(
            style_chart(fig, 350),
            use_container_width=True,
        )

    # REVENUE BY SEGMENT

    with right:

        fig = px.bar(
            segment_revenue,
            x="Segment",
            y="Revenue",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={
                "Segment": SEGMENT_ORDER,
            },
            title="Revenue by customer segment",
        )

        fig.update_traces(
            marker_line_width=0,
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Customer segment",
            yaxis_title="Revenue",
        )

        st.plotly_chart(
            style_chart(fig, 350),
            use_container_width=True,
        )

    # SEGMENT DESCRIPTIONS

    st.markdown(
        '<div class="section-title">Understand your customer segments</div>',
        unsafe_allow_html=True,
    )

    descriptions = {
        "High-Value": (
            "Recent, frequent customers who contribute "
            "significantly to total spending."
        ),
        "Regular": (
            "Customers who purchase repeatedly and "
            "contribute consistent revenue."
        ),
        "Occasional": (
            "Customers with relatively recent but "
            "less frequent purchases."
        ),
        "At-Risk": (
            "Customers who have not purchased recently "
            "and may need re-engagement."
        ),
    }

    segment_columns = st.columns(2)

    for index, segment in enumerate(SEGMENT_ORDER):

        with segment_columns[index % 2]:

            color = SEGMENT_COLORS[segment]

            st.markdown(
                f"""
                <div class="segment-card">
                    <div style="
                        display:flex;
                        justify-content:space-between;
                        align-items:center;
                    ">
                        <div class="segment-name"
                             style="color:{color};">
                            {segment}
                        </div>
                        <div style="
                            color:{color};
                            font-weight:800;
                            font-size:18px;
                        ">
                            {int(segment_counts.loc[
                                segment_counts["Segment"] == segment,
                                "Customers"
                            ].iloc[0]):,}
                        </div>
                    </div>
                    <div class="segment-description">
                        {descriptions[segment]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # RFM PROFILE TABLE

    st.markdown(
        '<div class="section-title">Average RFM customer profile</div>',
        unsafe_allow_html=True,
    )

    st.dataframe(
        segment_profile.style.format(
            {
                "Recency": "{:.2f}",
                "Frequency": "{:.2f}",
                "Monetary": "{:,.2f}",
            }
        ),
        use_container_width=True,
    )


# ============================================================
# PAGE 2 — EXPLORATORY DATA ANALYSIS
# ============================================================

elif page == "EDA":

    page_header(
        "DATA ANALYTICS / EXPLORATION",
        "Exploratory Data Analysis",
        "Explore revenue trends, product performance, "
        "country-level activity, and customer spending.",
    )

    # MONTHLY REVENUE

    st.markdown(
        '<div class="section-title">Monthly revenue trend</div>',
        unsafe_allow_html=True,
    )

    monthly = (
        df.groupby("Month")["TotalPrice"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        monthly,
        x="Month",
        y="TotalPrice",
        markers=True,
        title="Monthly revenue over time",
    )

    fig.update_traces(
        line=dict(
            color=PURPLE,
            width=3,
        ),
        marker=dict(
            color=TEAL,
            size=7,
        ),
    )

    st.plotly_chart(
        style_chart(fig, 370),
        use_container_width=True,
    )

    # COUNTRY AND PRODUCT ANALYSIS

    st.markdown(
        '<div class="section-title">Country and product performance</div>',
        unsafe_allow_html=True,
    )

    a, b = st.columns(2)

    with a:

        country = (
            df.groupby("Country")["TotalPrice"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            country.sort_values("TotalPrice"),
            x="TotalPrice",
            y="Country",
            orientation="h",
            title="Top 10 countries by revenue",
        )

        fig.update_traces(
            marker_color=TEAL,
        )

        fig.update_layout(
            yaxis_title="",
            xaxis_title="Revenue",
        )

        st.plotly_chart(
            style_chart(fig, 390),
            use_container_width=True,
        )

    with b:

        top_qty = (
            df.groupby("Description")["Quantity"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            top_qty.sort_values("Quantity"),
            x="Quantity",
            y="Description",
            orientation="h",
            title="Top 10 best-selling products",
        )

        fig.update_traces(
            marker_color=PURPLE,
        )

        fig.update_layout(
            yaxis_title="",
            xaxis_title="Quantity sold",
        )

        st.plotly_chart(
            style_chart(fig, 390),
            use_container_width=True,
        )

    # INVOICE AND CUSTOMER SPENDING

    st.markdown(
        '<div class="section-title">Spending distributions</div>',
        unsafe_allow_html=True,
    )

    inv = (
        df.groupby("InvoiceNo")["TotalPrice"]
        .sum()
        .reset_index()
    )

    cust = (
        df.groupby("CustomerID")["TotalPrice"]
        .sum()
        .reset_index()
    )

    c, d = st.columns(2)

    with c:

        fig = px.histogram(
            inv,
            x="TotalPrice",
            nbins=60,
            title="Invoice value distribution",
        )

        fig.update_traces(
            marker_color=GOLD,
            opacity=0.85,
        )

        st.plotly_chart(
            style_chart(fig, 320),
            use_container_width=True,
        )

    with d:

        fig = px.histogram(
            cust,
            x="TotalPrice",
            nbins=60,
            title="Customer spending distribution",
        )

        fig.update_traces(
            marker_color=CORAL,
            opacity=0.85,
        )

        st.plotly_chart(
            style_chart(fig, 320),
            use_container_width=True,
        )

    # RFM DISTRIBUTIONS

    st.markdown(
        '<div class="section-title">RFM distributions</div>',
        unsafe_allow_html=True,
    )

    r1, r2, r3 = st.columns(3)

    with r1:

        fig = px.histogram(
            rfm,
            x="Recency",
            nbins=40,
            title="Recency",
        )

        fig.update_traces(
            marker_color=PURPLE,
        )

        st.plotly_chart(
            style_chart(fig, 290),
            use_container_width=True,
        )

    with r2:

        fig = px.histogram(
            rfm,
            x="Frequency",
            nbins=40,
            title="Frequency",
        )

        fig.update_traces(
            marker_color=TEAL,
        )

        st.plotly_chart(
            style_chart(fig, 290),
            use_container_width=True,
        )

    with r3:

        fig = px.histogram(
            rfm,
            x="Monetary",
            nbins=40,
            title="Monetary",
        )

        fig.update_traces(
            marker_color=GOLD,
        )

        st.plotly_chart(
            style_chart(fig, 290),
            use_container_width=True,
        )

    st.caption(
        "RFM distributions are shown before log transformation. "
        "The clustering model uses log1p transformation and the saved scaler."
    )


# ============================================================
# PAGE 3 — CLUSTERING
# ============================================================

elif page == "Clustering":

    page_header(
        "MACHINE LEARNING / CUSTOMER GROUPS",
        "Customer Clustering",
        "Evaluate clustering quality and explore the customer groups "
        "identified by your saved K-Means model.",
    )

    st.markdown(
        """
        <div class="panel">
            <div style="
                color:#B8A7FF;
                font-size:10px;
                font-weight:800;
                letter-spacing:1.4px;
            ">
                CLUSTERING METHODOLOGY
            </div>
            <div style="
                color:#C6CDDA;
                font-size:12px;
                line-height:1.8;
                margin-top:8px;
            ">
                RFM features are log-transformed and standardized.
                The saved K-Means model assigns customers to four segments.
                The elbow and silhouette charts below evaluate alternative
                cluster counts without replacing your saved model.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ELBOW AND SILHOUETTE

    st.markdown(
        '<div class="section-title">Cluster evaluation</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("Calculating cluster evaluation scores..."):

        scores = calculate_cluster_scores(
            rfm_scaled
        )

    e1, e2 = st.columns(2)

    with e1:

        fig = px.line(
            scores,
            x="k",
            y="Inertia",
            markers=True,
            title="Elbow method",
        )

        fig.update_traces(
            line=dict(
                color=PURPLE,
                width=3,
            ),
            marker=dict(
                color=PURPLE,
                size=8,
            ),
        )

        fig.update_layout(
            xaxis_title="Number of clusters (K)",
            yaxis_title="Inertia",
        )

        st.plotly_chart(
            style_chart(fig, 340),
            use_container_width=True,
        )

    with e2:

        fig = px.line(
            scores,
            x="k",
            y="Silhouette",
            markers=True,
            title="Silhouette score",
        )

        fig.update_traces(
            line=dict(
                color=TEAL,
                width=3,
            ),
            marker=dict(
                color=TEAL,
                size=8,
            ),
        )

        fig.update_layout(
            xaxis_title="Number of clusters (K)",
            yaxis_title="Silhouette score",
        )

        st.plotly_chart(
            style_chart(fig, 340),
            use_container_width=True,
        )

    best_score = scores.loc[
        scores["Silhouette"].idxmax()
    ]

    st.info(
        f"Highest silhouette score in this evaluation: "
        f"K = {int(best_score['k'])}, "
        f"score = {best_score['Silhouette']:.4f}. "
        f"Your deployed model remains the saved K-Means model "
        f"with {kmeans.n_clusters} clusters."
    )

    # 3D CLUSTER VISUALIZATION

    st.markdown(
        '<div class="section-title">3D customer cluster visualization</div>',
        unsafe_allow_html=True,
    )

    cluster_data = rfm.reset_index()

    fig = px.scatter_3d(
        cluster_data,
        x="Recency",
        y="Frequency",
        z="Monetary",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        category_orders={
            "Segment": SEGMENT_ORDER,
        },
        log_y=True,
        log_z=True,
        opacity=0.65,
        title="Customer clusters based on RFM features",
        hover_data=[
            "CustomerID",
            "Cluster",
        ],
    )

    fig.update_layout(
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(
                backgroundcolor="rgba(0,0,0,0)",
                gridcolor="#29364B",
                color="#C6CDDA",
            ),
            yaxis=dict(
                backgroundcolor="rgba(0,0,0,0)",
                gridcolor="#29364B",
                color="#C6CDDA",
            ),
            zaxis=dict(
                backgroundcolor="rgba(0,0,0,0)",
                gridcolor="#29364B",
                color="#C6CDDA",
            ),
        )
    )

    st.plotly_chart(
        style_chart(fig, 570),
        use_container_width=True,
    )

    # CLUSTER PROFILES

    st.markdown(
        '<div class="section-title">Cluster profiles</div>',
        unsafe_allow_html=True,
    )

    st.dataframe(
        segment_profile.style.format(
            {
                "Recency": "{:.2f}",
                "Frequency": "{:.2f}",
                "Monetary": "{:,.2f}",
            }
        ),
        use_container_width=True,
    )

    st.caption(
        "The profile table is calculated from the customer assignments "
        "made by your saved model."
    )

    with st.expander("View cluster evaluation results"):

        st.dataframe(
            scores.style.format(
                {
                    "Inertia": "{:,.2f}",
                    "Silhouette": "{:.4f}",
                }
            ),
            use_container_width=True,
        )


# ============================================================
# PAGE 4 — PREDICT CUSTOMER SEGMENT
# ============================================================

elif page == "Predict Segment":

    page_header(
        "MACHINE LEARNING / RFM PREDICTION",
        "Predict Customer Segment",
        "Enter RFM values to identify which customer segment "
        "a customer belongs to.",
    )

    st.markdown(
        """
        <div class="panel">
            <div style="
                color:#B8A7FF;
                font-size:10px;
                font-weight:800;
                letter-spacing:1.4px;
            ">
                HOW IT WORKS
            </div>
            <div style="
                color:#C6CDDA;
                font-size:12px;
                line-height:1.8;
                margin-top:8px;
            ">
                The application applies log1p transformation,
                uses your saved StandardScaler, and predicts the
                customer's cluster with your saved K-Means model.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-title">Enter customer RFM details</div>',
        unsafe_allow_html=True,
    )

    with st.form("customer_prediction_form"):

        c1, c2, c3 = st.columns(3)

        with c1:

            recency = st.number_input(
                "Recency (days since last purchase)",
                min_value=0,
                value=30,
                step=1,
            )

        with c2:

            frequency = st.number_input(
                "Frequency (number of purchases)",
                min_value=1,
                value=5,
                step=1,
            )

        with c3:

            monetary = st.number_input(
                "Monetary (total spend)",
                min_value=0.0,
                value=500.0,
                step=50.0,
            )

        submitted = st.form_submit_button(
            "Predict Customer Segment",
            use_container_width=True,
        )

    if submitted:

        try:

            user = pd.DataFrame(
                [
                    [
                        recency,
                        frequency,
                        monetary,
                    ]
                ],
                columns=[
                    "Recency",
                    "Frequency",
                    "Monetary",
                ],
            )

            user_scaled = log_scale(
                user,
                scaler,
            )

            predicted_cluster = int(
                kmeans.predict(user_scaled)[0]
            )

            predicted_segment = SEGMENT_MAPPING[
                predicted_cluster
            ]

            color = SEGMENT_COLORS[
                predicted_segment
            ]

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">
                        PREDICTION RESULT
                    </div>
                    <div class="result-value"
                         style="color:{color};">
                        {predicted_segment}
                    </div>
                    <div style="
                        color:#B8C1D2;
                        font-size:12px;
                        line-height:1.7;
                    ">
                        The customer has been assigned to the
                        {predicted_segment} segment.
                    </div>
                    <div style="
                        color:#8491A8;
                        font-size:10px;
                        margin-top:12px;
                    ">
                        Predicted K-Means cluster: {predicted_cluster}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # CUSTOMER INPUT SUMMARY

            st.markdown(
                '<div class="section-title">Submitted RFM values</div>',
                unsafe_allow_html=True,
            )

            a, b, c = st.columns(3)

            a.metric(
                "Recency",
                f"{recency:,} days",
            )

            b.metric(
                "Frequency",
                f"{frequency:,}",
            )

            c.metric(
                "Monetary",
                f"{monetary:,.2f}",
            )

            # SEGMENT PROFILE

            st.markdown(
                '<div class="section-title">Average segment profile</div>',
                unsafe_allow_html=True,
            )

            avg = segment_profile.loc[
                predicted_segment
            ]

            p1, p2, p3 = st.columns(3)

            p1.metric(
                "Average Recency",
                f"{avg['Recency']:.1f} days",
            )

            p2.metric(
                "Average Frequency",
                f"{avg['Frequency']:.1f}",
            )

            p3.metric(
                "Average Monetary",
                f"{avg['Monetary']:,.2f}",
            )

        except Exception as error:

            st.error(
                "Customer prediction could not be completed."
            )

            st.code(str(error))

    # SEGMENT REFERENCE

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Customer segment reference</div>',
        unsafe_allow_html=True,
    )

    descriptions = {
        "High-Value": (
            "Recent, frequent customers with high spending."
        ),
        "Regular": (
            "Customers who purchase repeatedly."
        ),
        "Occasional": (
            "Customers with less frequent purchases."
        ),
        "At-Risk": (
            "Customers with longer periods since their last purchase."
        ),
    }

    a, b = st.columns(2)

    for index, segment in enumerate(SEGMENT_ORDER):

        with (a if index % 2 == 0 else b):

            st.markdown(
                f"""
                <div class="segment-card">
                    <div class="segment-name"
                         style="color:{SEGMENT_COLORS[segment]};">
                        {segment}
                    </div>
                    <div class="segment-description">
                        {descriptions[segment]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ============================================================
# PAGE 5 — PRODUCT RECOMMENDATIONS
# ============================================================

elif page == "Recommend Products":

    page_header(
        "RECOMMENDATION ENGINE / ITEM SIMILARITY",
        "Product Recommendations",
        "Discover products with similar customer purchasing patterns "
        "using item-based collaborative filtering.",
    )

    st.markdown(
        """
        <div class="panel">
            <div style="
                color:#55D6BE;
                font-size:10px;
                font-weight:800;
                letter-spacing:1.4px;
            ">
                ITEM-BASED COLLABORATIVE FILTERING
            </div>
            <div style="
                color:#C6CDDA;
                font-size:12px;
                line-height:1.8;
                margin-top:8px;
            ">
                Choose a product from your existing product catalogue.
                The saved recommendation model will identify five similar
                products using customer purchase patterns.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # PRODUCT SELECTOR

    st.markdown(
        '<div class="section-title">Select a product</div>',
        unsafe_allow_html=True,
    )

    products = matrix.index.tolist()

    chosen = st.selectbox(
        "Search or select a product",
        options=products,
        index=None,
        placeholder="Start typing a product name...",
        key="selected_product",
    )

    if st.button(
        "Generate Recommendations",
        use_container_width=True,
        disabled=chosen is None,
    ):

        try:

            recommendations = recommend_products(
                chosen,
                matrix,
                rec_model,
                n=5,
            )

            st.session_state["recommendation_results"] = recommendations

            st.session_state["recommendation_product"] = chosen

        except Exception as error:

            st.error(
                "Could not generate product recommendations."
            )

            st.code(str(error))

    # RECOMMENDATION RESULTS

    if "recommendation_results" in st.session_state:

        selected_product = st.session_state[
            "recommendation_product"
        ]

        recommendations = st.session_state[
            "recommendation_results"
        ]

        st.markdown("---")

        st.markdown(
            '<div class="section-title">Recommendation results</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="panel">
                <div style="
                    color:#929DB2;
                    font-size:9px;
                    font-weight:800;
                    letter-spacing:1.4px;
                ">
                    SELECTED PRODUCT
                </div>
                <div style="
                    color:#F0F2FA;
                    font-size:15px;
                    font-weight:700;
                    margin-top:8px;
                    overflow-wrap:anywhere;
                ">
                    {pd.io.formats.printing.format_object_summary(
                        selected_product
                    ) if False else selected_product}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if recommendations:

            for rank, (name, score) in enumerate(
                recommendations,
                start=1,
            ):

                safe_name = (
                    str(name)
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )

                st.markdown(
                    f"""
                    <div class="recommendation-card">
                        <div class="recommendation-rank">
                            RECOMMENDATION {rank:02d}
                        </div>
                        <div class="recommendation-name">
                            {safe_name}
                        </div>
                        <div class="recommendation-score">
                            Similarity score: {score:.4f}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            export_df = pd.DataFrame(
                recommendations,
                columns=[
                    "Product",
                    "Similarity",
                ],
            )

            export_df.insert(
                0,
                "Rank",
                range(1, len(export_df) + 1),
            )

            st.download_button(
                "Download recommendations as CSV",
                data=export_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="shopper_spectrum_recommendations.csv",
                mime="text/csv",
                use_container_width=True,
            )

        else:

            st.warning(
                "No recommendations were returned for this product."
            )

    # SIMILARITY HEATMAP

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Product similarity heatmap</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Similarity between the 15 best-selling products "
        "available in your saved product-customer matrix."
    )

    top15 = (
        df.groupby("Description")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .index
    )

    top15 = [
        product
        for product in top15
        if product in matrix.index
    ]

    if len(top15) >= 2:

        similarity_matrix = cosine_similarity(
            matrix.loc[top15]
        )

        heatmap_data = pd.DataFrame(
            similarity_matrix,
            index=top15,
            columns=top15,
        )

        fig = px.imshow(
            heatmap_data,
            color_continuous_scale=[
                "#172131",
                "#6154A8",
                "#B8A7FF",
            ],
            aspect="auto",
            title="Product-to-product similarity",
            labels={
                "x": "Product",
                "y": "Product",
                "color": "Similarity",
            },
        )

        fig.update_layout(
    xaxis_tickangle=-45,
    font=dict(
        color="#F0F2FA",
    ),
    xaxis=dict(
        tickfont=dict(
            color="#B8A7FF",
            size=10,
        ),
    ),
    yaxis=dict(
        tickfont=dict(
            color="#B8A7FF",
            size=10,
        ),
    ),
)

        st.plotly_chart(
            style_chart(fig, 570),
            use_container_width=True,
        )

    else:

        st.warning(
            "Not enough matching products were found to build the heatmap."
        )

    # RECOMMENDATION ENGINE DETAILS

    st.markdown(
        '<div class="section-title">How recommendations work</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:

        st.markdown(
            """
            <div class="info-card">
                <h4>Product-customer matrix</h4>
                <p>
                    Represents product purchase patterns across customers.
                    Each product is represented by its customer interaction vector.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:

        st.markdown(
            """
            <div class="info-card">
                <h4>Similarity-based ranking</h4>
                <p>
                    The saved nearest-neighbour model retrieves products
                    with similar purchase patterns and ranks them by similarity.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# 13. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        SHOPPER SPECTRUM
        &nbsp; · &nbsp;
        CUSTOMER SEGMENTATION & PRODUCT RECOMMENDATIONS
        <br><br>
        Built with Python · Scikit-learn · Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
