import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path



st.set_page_config(
    page_title="Smart City BI",
    layout="wide"
)



ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT /
    "data" /
    "processed" /
    "urban_dataset_clean.csv"
)

model = joblib.load(
    ROOT /
    "models" /
    "risk_model.pkl"
)



st.title(
    "Smart City Business Intelligence Platform"
)

st.markdown(
    "Urban Risk Prediction & Decision Support"
)


c1, c2, c3 = st.columns(3)

c1.metric(
    "Districts",
    df["district_id"].nunique()
)

c2.metric(
    "Average Risk",
    round(
        df["urban_risk_score"].mean(),
        1
    )
)

c3.metric(
    "Average Satisfaction",
    round(
        df["satisfaction_score"].mean(),
        1
    )
)



st.sidebar.header(
    "Filters"
)

year = st.sidebar.selectbox(
    "Year",
    sorted(
        df["year"].unique()
    )
)

filtered = (
    df[
        df["year"] == year
    ]
)



st.subheader(
    "Risk Distribution"
)

fig = px.histogram(
    filtered,
    x="urban_risk_score"
)

st.plotly_chart(
    fig,
    use_container_width=True
)



st.subheader(
    "Top Risk Districts"
)

top = (
    filtered
    .sort_values(
        "urban_risk_score",
        ascending=False
    )
    .head(10)
)

fig2 = px.bar(
    top,
    x="district_id",
    y="urban_risk_score"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)



st.subheader(
    "Scenario Prediction"
)

district = st.selectbox(
    "District",
    filtered["district_id"]
)

row = (
    filtered[
        filtered["district_id"]
        ==
        district
    ]
)

features = row.drop(
    columns=[
        "urban_risk_score"
    ]
)

risk = (
    model
    .predict(
        features
    )[0]
)

st.metric(
    "Predicted Urban Risk",
    round(
        risk,
        1
    )
)



st.subheader(
    "Scenario Simulator"
)

budget_change = st.slider(
    "Budget %",
    -50,
    100,
    0
)

traffic_change = st.slider(
    "Traffic %",
    -50,
    50,
    0
)

transport_change = st.slider(
    "Transport %",
    -50,
    50,
    0
)

scenario = (
    features
    .copy()
)

scenario["public_budget"] *= (
    1 +
    budget_change / 100
)

scenario["traffic_index"] *= (
    1 +
    traffic_change / 100
)

scenario["public_transport"] *= (
    1 +
    transport_change / 100
)

scenario["budget_per_person"] = (
    scenario["public_budget"]
    /
    scenario["population"]
)

scenario["transport_efficiency"] = (
    scenario["public_transport"]
    *
    scenario["satisfaction_score"]
    /
    100
)

scenario_prediction = (
    model
    .predict(
        scenario
    )[0]
)

policy_effect = (

    budget_change
    *
    -0.08

    +

    traffic_change
    *
    0.20

    +

    transport_change
    *
    -0.10
)

scenario_prediction += (
    policy_effect
)

scenario_prediction = max(
    0,
    min(
        100,
        scenario_prediction
    )
)

delta = (
    scenario_prediction
    -
    risk
)

st.metric(
    "Scenario Risk",
    round(
        scenario_prediction,
        1
    ),
    delta=round(
        delta,
        1
    )
)



st.subheader(
    "Recommendation"
)

if scenario_prediction > 55:

    st.error(
        """
Increase budget
Reduce traffic
Improve transport
"""
    )

elif scenario_prediction > 40:

    st.warning(
        """
Optimize services
Monitor conditions
"""
    )

else:

    st.success(
        """
Risk acceptable
Maintain policy
"""
    )



st.subheader(
    "Data Preview"
)

st.dataframe(
    filtered
)