import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import StandardScaler

# =========================================================
# 1. Page configuration
# =========================================================
st.set_page_config(
    page_title="Shop Customer Grouping | Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 2. Custom UI theme
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #0b1120;
        --panel: #111b2e;
        --panel-soft: #152238;
        --border: rgba(148, 163, 184, .16);
        --muted: #91a1b8;
        --text: #edf4ff;
        --teal: #2dd4bf;
        --blue: #60a5fa;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 82% 0%, rgba(45, 212, 191, .08), transparent 28%),
            linear-gradient(135deg, #0b1120 0%, #0d1628 55%, #0b1120 100%);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(11, 17, 32, .75);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101a2b 0%, #0d1727 100%);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f3f7ff;
        letter-spacing: -.02em;
    }
    [data-testid="stSidebar"] .stMarkdown p {
        color: #aebbd0;
    }
    h1, h2, h3 {
        color: #f3f7ff !important;
        letter-spacing: -.035em;
    }
    h1 {
        font-weight: 800 !important;
        font-size: clamp(2rem, 3vw, 2.8rem) !important;
    }
    h2 { font-weight: 700 !important; }
    h3 { font-weight: 650 !important; }
    p, label, span { 
        color: inherit;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(21, 34, 56, .96), rgba(17, 27, 46, .96));
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, .12);
        min-height: 112px;
    }
    [data-testid="stMetricLabel"] {
        color: #9fb0c8 !important;
        font-size: .84rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #f4f8ff !important;
        font-weight: 750 !important;
    }
    [data-testid="stMetricDelta"] { font-size: .78rem; }
    div[data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid var(--border);
    }
    button[data-baseweb="tab"] {
        background: transparent;
        border-radius: 10px 10px 0 0;
        color: #aebbd0;
        font-weight: 650;
        padding: 12px 16px;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #5eead4;
        border-bottom: 2px solid #2dd4bf;
    }
    .hero {
        padding: 24px 26px;
        border: 1px solid rgba(45, 212, 191, .20);
        border-radius: 20px;
        background:
            radial-gradient(circle at 90% 15%, rgba(45, 212, 191, .15), transparent 30%),
            linear-gradient(120deg, rgba(21, 34, 56, .98), rgba(16, 31, 49, .95));
        margin-bottom: 22px;
    }
    .hero-kicker {
        color: #5eead4;
        font-size: .76rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .hero-title {
        color: #f5f8ff;
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -.04em;
        margin: 0 0 7px 0;
    }
    .hero-copy {
        color: #aebbd0;
        font-size: .95rem;
        margin: 0;
    }
    .section-eyebrow {
        color: #5eead4;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .segment-card {
        background: linear-gradient(145deg, rgba(21, 34, 56, .96), rgba(17, 27, 46, .96));
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 16px 17px;
        min-height: 132px;
        margin-bottom: 10px;
    }
    .segment-card .segment-name {
        color: #eaf2ff;
        font-size: .91rem;
        font-weight: 700;
        line-height: 1.35;
        margin-bottom: 9px;
    }
    .segment-card .segment-number {
        color: #5eead4;
        font-size: 1.55rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .segment-card .segment-caption {
        color: #91a1b8;
        font-size: .77rem;
        margin-top: 5px;
    }
    .result-card {
        background: linear-gradient(145deg, rgba(13, 75, 69, .55), rgba(17, 34, 54, .95));
        border: 1px solid rgba(45, 212, 191, .28);
        border-radius: 15px;
        padding: 16px;
        margin-top: 8px;
    }
    .result-label {
        color: #5eead4;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .result-name {
        color: #f3fffd;
        font-size: 1.05rem;
        font-weight: 750;
        margin: 7px 0;
        line-height: 1.35;
    }
    .result-copy {
        color: #b6c8d8;
        font-size: .86rem;
        line-height: 1.55;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid rgba(45, 212, 191, .3);
        font-weight: 700;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }
    hr {
        border-color: var(--border);
    }
    .small-note {
        color: #91a1b8;
        font-size: .82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# 3. Load data and model
# =========================================================
@st.cache_data
def load_data():
    data = pd.read_csv("data/customers_grouped.csv")
    data.columns = [column.strip() for column in data.columns]
    return data


@st.cache_resource
def load_model():
    return joblib.load("export/models/kmeans_model.joblib")


df = load_data()
model = load_model()

# Detect column names dynamically, matching the existing project structure.
income_col = [c for c in df.columns if "Income" in c][0]
score_col = [c for c in df.columns if "Spending" in c][0]
age_col = [c for c in df.columns if "Age" in c][0]
gender_col = [c for c in df.columns if "Gender" in c or "Genre" in c][0]
cluster_col = [
    c for c in df.columns if "Cluster" in c or "Group" in c or "Label" in c
][-1]

# =========================================================
# 4. Map cluster IDs to customer personas
# =========================================================
cluster_means = df.groupby(cluster_col)[[income_col, score_col]].mean()
med_income = df[income_col].median()
med_score = df[score_col].median()

persona_map = {}
strategy_map = {}

for cluster_id, row in cluster_means.iterrows():
    income, spending = row[income_col], row[score_col]

    if income > med_income + 10 and spending > med_score + 10:
        persona_map[cluster_id] = "Target Champions (High Value / VIP)"
        strategy_map[cluster_id] = (
            "Prioritize retention via exclusive loyalty tiers, VIP concierge "
            "perks, and early access to new luxury collections."
        )
    elif income > med_income + 10 and spending < med_score - 10:
        persona_map[cluster_id] = "Careful / Affluent Savers (High Income, Low Spend)"
        strategy_map[cluster_id] = (
            "Focus on quality guarantees, value-driven bundles, and personalized "
            "recommendations to unlock untapped wallet share."
        )
    elif income < med_income - 10 and spending > med_score + 10:
        persona_map[cluster_id] = "Careless / Impulsive Spenders (High Spend, Lower Income)"
        strategy_map[cluster_id] = (
            "Capture high engagement through flash sales, Buy-Now-Pay-Later "
            "options, and trendy, accessible arrivals."
        )
    elif income < med_income - 10 and spending < med_score - 10:
        persona_map[cluster_id] = "Sensible / Budget-Conscious (Low Engagement)"
        strategy_map[cluster_id] = (
            "Target with discount coupons, clearance events, and everyday-value "
            "essential promotions."
        )
    else:
        persona_map[cluster_id] = "Standard / Core"
        strategy_map[cluster_id] = (
            "Maintain steady engagement with seasonal promotions, cross-selling, "
            "and point-based loyalty rewards."
        )

df["Segment Persona"] = df[cluster_col].map(persona_map)

persona_order = [
    "Sensible / Budget-Conscious (Low Engagement)",
    "Careless / Impulsive Spenders (High Spend, Lower Income)",
    "Standard / Core",
    "Target Champions (High Value / VIP)",
    "Careful / Affluent Savers (High Income, Low Spend)",
]
persona_colors = {
    persona_order[0]: "#818cf8",
    persona_order[1]: "#fb7185",
    persona_order[2]: "#2dd4bf",
    persona_order[3]: "#a78bfa",
    persona_order[4]: "#f59e0b",
}

# =========================================================
# 5. Live customer predictor
# =========================================================
st.sidebar.markdown("## 🎯 LiveCustomer Predictor")
st.sidebar.markdown(
    '<p class="small-note"> Adjust the sliders to classify a customer in real time. </p>',
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")

input_income = st.sidebar.slider(
    "Annual Income (k$)",
    min_value=int(df[income_col].min()),
    max_value=int(df[income_col].max()),
    value=min(75, int(df[income_col].max())),
    step=1,
)
input_score = st.sidebar.slider(
    "Spending Score (1–100)",
    min_value=1,
    max_value=100,
    value=80,
    step=1,
)

raw_input = pd.DataFrame(
    [[input_income, input_score]], columns=[income_col, score_col]
)

if isinstance(model, dict):
    estimator = next(v for v in model.values() if hasattr(v, "predict"))
else:
    estimator = model

if hasattr(estimator, "named_steps"):
    pred_cluster = int(estimator.predict(raw_input)[0])
else:
    scaler = StandardScaler().fit(df[[income_col, score_col]])
    scaled_input = scaler.transform(raw_input)
    pred_cluster = int(estimator.predict(scaled_input)[0])

pred_persona = persona_map.get(pred_cluster, f"Cluster {pred_cluster}")
pred_strategy = strategy_map.get(
    pred_cluster, "Standard marketing engagement."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Prediction result")
st.sidebar.markdown(
    f"""
    <div class="result-card">
        <div class="result-label">Predicted customer segment</div>
        <div class="result-name">{pred_persona}</div>
        <div class="result-copy">Cluster {pred_cluster}</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown("### Recommended action")
st.sidebar.info(pred_strategy)
st.sidebar.caption(
    f"Input profile · ${input_income}k annual income · "
    f"{input_score}/100 spending score"
)

# =========================================================
# 6. Main dashboard header
# =========================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker"></div>
        <div class="hero-title">Shop Customer Grouping Dashboard</div>
        <p class="hero-copy">
            Interactive K-Means clustering analysis (k = 5) exploring shopper behavior across Annual Income and Spending Score
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI metrics
metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Total customers", f"{len(df):,}", help="Customers in the grouped dataset")
metric2.metric("Average annual income", f"${df[income_col].mean():.1f}k")
metric3.metric("Average spending score", f"{df[score_col].mean():.1f} / 100")
metric4.metric("Active segments", f"{df[cluster_col].nunique()}")

st.markdown("")
st.markdown('<div class="section-eyebrow">Explore your customer base</div>', unsafe_allow_html=True)

# =========================================================
# 7. Tabs
# =========================================================
tab1, tab2, tab3 = st.tabs(
    [
        "📊  Segment overview",
        "👥  Demographic insights",
        "🗂️  Customer data explorer",
    ]
)

# Shared Plotly layout
plotly_template = "plotly_dark"
plotly_layout = dict(
    template=plotly_template,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#cbd5e1"),
    title_font=dict(size=16, color="#f1f5f9"),
    legend=dict(
        bgcolor="rgba(17,27,46,.72)",
        bordercolor="rgba(148,163,184,.14)",
        borderwidth=1,
        font=dict(size=10),
    ),
    margin=dict(l=20, r=20, t=55, b=25),
)

with tab1:
    st.subheader(" Customer Segments: Annual Income vs. Spending Score")
    st.caption(
        " The red star (★) shows where your simulated customer from the sidebar lands. "
         
    )

    left, right = st.columns([2.2, 1])

    with left:
        fig_scatter = px.scatter(
            df,
            x=income_col,
            y=score_col,
            color="Segment Persona",
            color_discrete_map=persona_colors,
            category_orders={"Segment Persona": persona_order},
            hover_data={
                age_col: True,
                gender_col: True,
                cluster_col: True,
                income_col: ":.1f",
                score_col: ":.1f",
            },
            labels={
                income_col: "Annual income (k$)",
                score_col: "Spending score",
                "Segment Persona": "Customer segment",
            },
        )
        fig_scatter.update_traces(
            marker=dict(size=10, opacity=0.82, line=dict(width=0.7, color="#0b1120"))
        )
        fig_scatter.add_trace(
            go.Scatter(
                x=[input_income],
                y=[input_score],
                mode="markers+text",
                marker=dict(
                    size=19,
                    color="#f8fafc",
                    symbol="star",
                    line=dict(width=2, color="#f43f5e"),
                ),
                text=["You"],
                textposition="top center",
                textfont=dict(color="#f8fafc", size=11),
                name="Simulated customer",
                hovertemplate=(
                    "Simulated customer<br>Income: $%{x}k"
                    "<br>Spending score: %{y}<extra></extra>"
                ),
            )
        )
        fig_scatter.update_layout(
            **plotly_layout,
            height=540,
            xaxis=dict(
                title="Annual income (k$)",
                gridcolor="rgba(148,163,184,.13)",
                zeroline=False,
            ),
            yaxis=dict(
                title="Spending score (1–100)",
                gridcolor="rgba(148,163,184,.13)",
                zeroline=False,
                range=[0, 105],
            ),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with right:
        st.markdown("#### Your simulated customer")
        st.markdown(
            f"""
            <div class="segment-card">
                <div class="section-eyebrow">Predicted segment</div>
                <div class="segment-name">{pred_persona}</div>
                <div class="segment-number">#{pred_cluster}</div>
                <div class="segment-caption">Assigned K-Means cluster</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### Segment snapshot")
        segment_counts = df["Segment Persona"].value_counts()
        for persona in persona_order:
            count = int(segment_counts.get(persona, 0))
            percentage = count / len(df) * 100 if len(df) else 0
            st.markdown(
                f"**{persona.split('(')[0].strip()}**  \n"
                f"<span style='color:#5eead4;font-weight:700'>{count}</span>"
                f"<span style='color:#91a1b8'> customers · {percentage:.1f}%</span>",
                unsafe_allow_html=True,
            )
            st.progress(percentage / 100)

    st.markdown("---")
    st.subheader("Customer segment profiles")
    summary = (
        df.groupby("Segment Persona")
        .agg(
            Customers=(age_col, "count"),
            Average_Age=(age_col, "mean"),
            Average_Income=(income_col, "mean"),
            Average_Spending=(score_col, "mean"),
        )
        .round(1)
        .reindex(persona_order)
        .dropna(how="all")
    )

    segment_columns = st.columns(3)
    for index, (persona, row) in enumerate(summary.iterrows()):
        with segment_columns[index % 3]:
            st.markdown(
                f"""
                <div class="segment-card">
                    <div class="segment-name">{persona}</div>
                    <div class="segment-number">{int(row['Customers'])}</div>
                    <div class="segment-caption">Customers in this segment</div>
                    <hr style="border-color:rgba(148,163,184,.15)">
                    <div class="segment-caption">
                        Avg. income: ${row['Average_Income']:.1f}k<br>
                        Avg. spending: {row['Average_Spending']:.1f}/100<br>
                        Avg. age: {row['Average_Age']:.1f} years
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab2:
    st.subheader("Demographic insights")
    st.caption("Compare age and gender patterns across the five customer segments.")

    age_col_chart, gender_col_chart = st.columns(2)

    with age_col_chart:
        fig_age = px.box(
            df,
            x="Segment Persona",
            y=age_col,
            color="Segment Persona",
            color_discrete_map=persona_colors,
            category_orders={"Segment Persona": persona_order},
            title="Age distribution by segment",
            labels={age_col: "Age (years)", "Segment Persona": "Segment"},
        )
        fig_age.update_layout(
            **plotly_layout,
            height=450,
            showlegend=False,
            xaxis_tickangle=-25,
            xaxis=dict(gridcolor="rgba(148,163,184,.10)"),
            yaxis=dict(gridcolor="rgba(148,163,184,.13)"),
        )
        st.plotly_chart(fig_age, use_container_width=True)

    with gender_col_chart:
        gender_counts = (
            df.groupby(["Segment Persona", gender_col])
            .size()
            .reset_index(name="Customers")
        )
        fig_gender = px.bar(
            gender_counts,
            x="Segment Persona",
            y="Customers",
            color=gender_col,
            barmode="group",
            title="Gender distribution by segment",
            labels={"Segment Persona": "Segment", "Customers": "Customer count"},
            color_discrete_sequence=["#2dd4bf", "#818cf8", "#f59e0b"],
        )
        fig_gender.update_layout(
            **plotly_layout,
            height=450,
            xaxis_tickangle=-25,
            xaxis=dict(gridcolor="rgba(148,163,184,.10)"),
            yaxis=dict(gridcolor="rgba(148,163,184,.13)"),
        )
        st.plotly_chart(fig_gender, use_container_width=True)

    st.markdown("---")
    st.subheader("Demographic summary")
    demographic_summary = (
        df.groupby("Segment Persona")
        .agg(
            Customers=(age_col, "count"),
            Average_Age=(age_col, "mean"),
            Average_Income=(income_col, "mean"),
            Average_Spending=(score_col, "mean"),
        )
        .round(1)
        .reset_index()
    )
    st.dataframe(demographic_summary, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Segment explorer")
    st.caption(
        "Filter the labeled customer dataset, inspect individual records, "
        "and export the results."
    )

    selected_personas = st.multiselect(
        "Customer segments",
        options=persona_order,
        default=persona_order,
        help="Choose one or more customer segments to display.",
    )
    filtered_df = df[df["Segment Persona"].isin(selected_personas)].copy()

    search_term = st.text_input(
        "Search within the selected data",
        placeholder="Type a value to search across the visible columns...",
    )
    if search_term:
        mask = filtered_df.astype(str).apply(
            lambda column: column.str.contains(search_term, case=False, na=False)
        ).any(axis=1)
        filtered_df = filtered_df[mask]

    count_col1, count_col2 = st.columns(2)
    count_col1.metric("Matching customers", f"{len(filtered_df):,}")
    count_col2.metric(
        "Segments selected",
        f"{filtered_df['Segment Persona'].nunique() if not filtered_df.empty else 0}",
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        height=420,
    )

    csv_data = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download filtered customer data",
        data=csv_data,
        file_name="shop_customer_segments.csv",
        mime="text/csv",
        use_container_width=False,
    )

    st.markdown("---")
    st.subheader("Marketing strategy by segment")
    for persona in persona_order:
        if persona in selected_personas and persona in strategy_map.values():
            pass

    for cluster_id, persona in persona_map.items():
        if persona in selected_personas:
            with st.expander(f"{persona} · Cluster {cluster_id}"):
                st.write(strategy_map[cluster_id])

# =========================================================
# 8. Footer
# =========================================================
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;color:#718198;font-size:.78rem;padding:8px 0 18px">
        Shop Customer Grouping · K-Means Customer Segmentation
        <br>Built for customer analytics and data-driven decision-making.
    </div>
    """,
    unsafe_allow_html=True,
)
