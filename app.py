
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Credit Risk Segmentation Dashboard", layout="wide")

# ---------------------------------------------------------------
# Data loading -- reads the artifacts produced by the ML pipeline notebook.
# In production this would point at the warehouse table refreshed by the nightly job.
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    profile = pd.read_csv("cluster_profile.csv")
    customers = pd.read_csv("customer_segments.csv")
    return profile, customers

profile_df, customers_df = load_data()

COHORT_COLORS = {
    "High-Value, Low-Risk": "#2E5077",
    "Premium Transactors": "#79A3B1",
    "Revolvers / High-Risk": "#C1444B",
    "Low-Engagement / Dormant": "#E8A24A",
}

# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.title("Credit Risk Segmentation | Live Cohort Tracker")
st.caption(
    "Automated replacement for the manual spreadsheet segment review. "
    "Cohorts are produced by a KMeans clustering pipeline over 3-month behavioral features "
    "derived from each customer's credit score, income, debt-to-income ratio, and default history."
)

# ---------------------------------------------------------------
# Top-line metric cards
# ---------------------------------------------------------------
total_customers = int(profile_df["n_customers"].sum())
hv_row = profile_df.loc[profile_df["cohort_name"] == "High-Value, Low-Risk"].iloc[0]
risk_row = profile_df.loc[profile_df["cohort_name"] == "Revolvers / High-Risk"].iloc[0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Accounts", f"{total_customers:,}")
col2.metric(
    "High-Value, Low-Risk Share of Spend",
    f"{hv_row['pct_of_total_spend']:.1f}%",
    help="Share of total aggregate spend driven by the lowest-risk cohort.",
)
col3.metric(
    "Revolvers / High-Risk Accounts",
    f"{int(risk_row['n_customers']):,}",
    f"{risk_row['pct_of_customers']:.1f}% of base",
)
col4.metric(
    "Avg. Portfolio Utilization",
    f"{(customers_df['avg_utilization'] * customers_df.groupby('cluster')['avg_utilization'].transform('count')).sum() / len(customers_df) / len(customers_df):.1f}%"
    if False else f"{customers_df['avg_utilization'].mean():.1f}%",
)

st.divider()

# ---------------------------------------------------------------
# Cohort comparison charts
# ---------------------------------------------------------------
left, right = st.columns([1.3, 1])

with left:
    st.subheader("Cohort Profile Comparison")
    metric_choice = st.selectbox(
        "Metric",
        ["avg_utilization", "avg_pay_ratio", "avg_monthly_spend"],
        format_func=lambda x: {
            "avg_utilization": "Avg. Utilization (%)",
            "avg_pay_ratio": "Avg. Payment-to-Spend Ratio",
            "avg_monthly_spend": "Avg. Monthly Spend ($)",
        }[x],
    )
    fig_bar = px.bar(
        profile_df.sort_values(metric_choice), x="cohort_name", y=metric_choice,
        color="cohort_name", color_discrete_map=COHORT_COLORS, text_auto=".2f",
    )
    fig_bar.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
    st.plotly_chart(fig_bar, use_container_width=True)

with right:
    st.subheader("Share of Aggregate Spend")
    fig_pie = px.pie(
        profile_df, names="cohort_name", values="pct_of_total_spend",
        color="cohort_name", color_discrete_map=COHORT_COLORS, hole=0.4,
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(fig_pie, use_container_width=True)

st.divider()

# ---------------------------------------------------------------
# PCA scatter
# ---------------------------------------------------------------
st.subheader("Customer Cohorts — 2D PCA Projection")
fig_scatter = px.scatter(
    customers_df, x="PC1", y="PC2", color="cohort_name",
    color_discrete_map=COHORT_COLORS, opacity=0.6,
    hover_data=["customer_id", "avg_utilization", "avg_pay_ratio", "avg_monthly_spend"],
)
st.plotly_chart(fig_scatter, use_container_width=True)

st.divider()

# ---------------------------------------------------------------
# Searchable customer-level table
# ---------------------------------------------------------------
st.subheader("Customer-Level Segment Lookup")
search_id = st.text_input("Search by Customer ID (optional)")
cohort_filter = st.multiselect(
    "Filter by cohort", options=profile_df["cohort_name"].tolist(),
    default=profile_df["cohort_name"].tolist(),
)

table_view = customers_df[customers_df["cohort_name"].isin(cohort_filter)]
if search_id:
    table_view = table_view[table_view["customer_id"].str.contains(search_id, case=False, na=False)]

st.dataframe(
    table_view[[
        "customer_id", "cohort_name", "avg_utilization", "avg_pay_ratio",
        "avg_monthly_spend", "CreditScore", "Income", "DebtToIncomeRatio", "DefaultHistory",
    ]].sort_values("avg_monthly_spend", ascending=False),
    use_container_width=True, height=350,
)
