import pandas as pd
import joblib

# ----------------

df = pd.read_csv(
    "data/processed/urban_dataset_clean.csv"
)

model = joblib.load(
    "models/risk_model.pkl"
)

# ----------------

district = 10

row = (
    df[
        df["district_id"]
        ==
        district
    ]
    .iloc[[0]]
)

base = (
    model
    .predict(
        row.drop(
            columns=[
                "urban_risk_score"
            ]
        )
    )[0]
)

# ----------------
# Scenario
# ----------------

scenario = row.copy()

scenario[
    "public_budget"
] *= 1.20

scenario[
    "traffic_index"
] *= 0.85

scenario[
    "public_transport"
] *= 1.15

new = (
    model
    .predict(
        scenario.drop(
            columns=[
                "urban_risk_score"
            ]
        )
    )[0]
)

# ----------------

print()

print(
    "District:",
    district
)

print()

print(
    "Current Risk:",
    round(
        base,
        2
    )
)

print()

print(
    "Scenario Risk:",
    round(
        new,
        2
    )
)

print()

print(
    "Improvement:",
    round(
        base-new,
        2
    )
)