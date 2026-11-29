import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Shop Customer Grouping",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# 2. Load Data & Model (Cached for Performance)
# ---------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/customers_grouped.csv")
    # Standardize column names just in case of slight variations
    df.columns = [c.strip() for c in df.columns]
    return df

@st.cache_resource
def load_model():
    return joblib.load("export/models/kmeans_model.joblib")

df = load_data()
model = load_model()

# Detect exact column names dynamically
income_col = [c for c in df.columns if "Income" in c][0]
score_col = [c for c in df.columns if "Spending" in c][0]
age_col = [c for c in df.columns if "Age" in c][0]
gender_col = [c for c in df.columns if "Gender" in c or "Genre" in c][0]
cluster_col = [c for c in df.columns if "Cluster" in c or "Group" in c or "Label" in c][-1]

# ---------------------------------------------------------
# 3. Map Cluster IDs to Human-Readable Personas Automatically
# ---------------------------------------------------------
# Compute cluster centroids in raw feature space to assign accurate names
# regardless of K-Means' random initial cluster numbering (0-4)
cluster_means = df.groupby(cluster_col)[[income_col, score_col]].mean()
med_income = df[income_col].median()
med_score = df[score_col].median()

persona_map = {}
strategy_map = {}

for cid, row in cluster_means.iterrows():
    inc, scr = row[income_col], row[score_col]
    if inc > med_income + 10 and scr > med_score + 10:
        persona_map[cid] = "Target Champions (High Value / VIP)"
        strategy_map[cid] = (
            "Prioritize retention via exclusive loyalty tiers, VIP concierge "
            "perks, and early access to new luxury collections."
        )
    elif inc > med_income + 10 and scr < med_score - 10:
        persona_map[cid] = "Careful / Affluent Savers (High Income, Low Spend)"
        strategy_map[cid] = (
            "Focus on quality guarantees, value-driven bundles, and personalized "
            "recommendations to unlock untapped wallet share."
        )
    elif inc < med_income - 10 and scr > med_score + 10:
        persona_map[cid] = "Careless / Impulsive Spenders (High Spend, Lower Income)"
        strategy_map[cid] = (
            "Capture high engagement through flash sales, Buy-Now-Pay-Later "
            "(BNPL) options, and trendy, accessible arrivals."
        )
    elif inc < med_income - 10 and scr < med_score - 10:
        persona_map[cid] = "Sensible / Budget-Conscious (Low Engagement)"
        strategy_map[cid] = (
            "Target with discount coupons, clearance events, and everyday-value "
            "essential promotions."
        )
    else:
        persona_map[cid] = "Standard / Core"
        strategy_map[cid] = (
            "Maintain steady engagement with seasonal promotions, cross-selling, "
            "and point-based loyalty rewards."
        )

df["Segment Persona"] = df[cluster_col].map(persona_map)

# ---------------------------------------------------------
# 4. Sidebar: Live Customer Segment Predictor
# ---------------------------------------------------------
st.sidebar.header("🎯 Live Customer Predictor")
st.sidebar.write("Adjust the sliders to classify a customer in real time:")

input_income = st.sidebar.slider(
    "Annual Income (k$)",
    min_value=int(df[income_col].min()),
    max_value=int(df[income_col].max()),
    value=75,
    step=1,
)

input_score = st.sidebar.slider(
    "Spending Score (1–100)",
    min_value=1,
    max_value=100,
    value=80,
    step=1,
)

# Handle prediction whether the joblib file is a dict bundle, Pipeline, or raw KMeans
raw_input = pd.DataFrame([[input_income, input_score]], columns=[income_col, score_col])

# Extract the KMeans estimator (whether inside a dict, Pipeline, or standalone)
if isinstance(model, dict):
    estimator = next(v for v in model.values() if hasattr(v, "predict"))
else:
    estimator = model

# Scale the 2 input features using the exact training distribution from df
raw_input = pd.DataFrame([[input_income, input_score]], columns=[income_col, score_col])

if hasattr(estimator, "named_steps"):
    pred_cluster = int(estimator.predict(raw_input)[0])
else:
    scaler = StandardScaler().fit(df[[income_col, score_col]])
    scaled_input = scaler.transform(raw_input)
    pred_cluster = int(estimator.predict(scaled_input)[0])

pred_persona = persona_map.get(pred_cluster, f"Cluster {pred_cluster}")
pred_strategy = strategy_map.get(pred_cluster, "Standard marketing engagement.")

st.sidebar.markdown("---")
st.sidebar.subheader("Prediction Result")
st.sidebar.success(f"**Segment:** {pred_persona} (Cluster {pred_cluster})")
st.sidebar.info(f"**Recommended Action:** {pred_strategy}")

# ---------------------------------------------------------
# 5. Main Dashboard Header & KPI Metrics
# ---------------------------------------------------------
st.title("🛍️ Shop Customer Grouping Dashboard")
st.markdown(
    "Interactive K-Means clustering analysis (`k = 5`) exploring shopper behavior "
    "across **Annual Income** and **Spending Score**."
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", f"{len(df):,}")
col2.metric("Avg. Annual Income", f"${df[income_col].mean():.1f}k")
col3.metric("Avg. Spending Score", f"{df[score_col].mean():.1f} / 100")
col4.metric("Active Segments", f"{df[cluster_col].nunique()} Clusters")

st.markdown("---")

# ---------------------------------------------------------
# 6. Tabs for Visual Exploration, Demographics & Data
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    ["📊 Cluster Visualization", "👥 Demographic Profiling", "🗂️ Segment Explorer & Data"]
)

with tab1:
    st.subheader("Customer Segments: Annual Income vs. Spending Score")
    st.caption(
        "The red star (★) shows where your simulated customer from the sidebar lands."
    )

    fig_scatter = px.scatter(
        df,
        x=income_col,
        y=score_col,
        color="Segment Persona",
        hover_data=[age_col, gender_col, cluster_col],
        labels={
            income_col: "Annual Income (k$)",
            score_col: "Spending Score (1–100)",
        },
        height=520,
    )

    # Overlay the live predicted point from the sidebar
    fig_scatter.add_trace(
        go.Scatter(
            x=[input_income],
            y=[input_score],
            mode="markers+text",
            marker=dict(
                size=18,
                color="red",
                symbol="star",
                line=dict(width=2, color="black"),
            ),
            text=["Simulated Customer"],
            textposition="top center",
            name="Simulated Customer",
        )
    )

    fig_scatter.update_traces(marker=dict(size=10, opacity=0.85), selector=dict(mode="markers"))
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab2:
    st.subheader("Age & Gender Breakdown Across Segments")
    c1, c2 = st.columns(2)

    with c1:
        fig_age = px.box(
            df,
            x="Segment Persona",
            y=age_col,
            color="Segment Persona",
            title="Age Distribution by Customer Persona",
            labels={age_col: "Age (Years)"},
        )
        fig_age.update_layout(showlegend=False, xaxis_tickangle=-20)
        st.plotly_chart(fig_age, use_container_width=True)

    with c2:
        gender_counts = (
            df.groupby(["Segment Persona", gender_col])
            .size()
            .reset_index(name="Count")
        )
        fig_gender = px.bar(
            gender_counts,
            x="Segment Persona",
            y="Count",
            color=gender_col,
            barmode="group",
            title="Gender Split by Customer Persona",
        )
        fig_gender.update_layout(xaxis_tickangle=-20)
        st.plotly_chart(fig_gender, use_container_width=True)

with tab3:
    st.subheader("Segment Summary Table")
    summary_df = (
        df.groupby([cluster_col, "Segment Persona"])
        .agg(
            Customers=(age_col, "count"),
            Avg_Age=(age_col, "mean"),
            Avg_Income_k=(income_col, "mean"),
            Avg_Spending_Score=(score_col, "mean"),
        )
        .round(1)
        .reset_index()
    )
    summary_df["Marketing Strategy"] = summary_df[cluster_col].map(strategy_map)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.subheader("Filter Raw Labeled Dataset")
    selected_persona = st.multiselect(
        "Filter by Segment Persona:",
        options=df["Segment Persona"].unique(),
        default=list(df["Segment Persona"].unique()),
    )
    filtered_df = df[df["Segment Persona"].isin(selected_persona)]
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)