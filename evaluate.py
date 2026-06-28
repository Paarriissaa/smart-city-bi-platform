import pandas as pd
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    r2_score
)

from sklearn.model_selection import (
    train_test_split
)

# ----------------

df = pd.read_csv(
    "data/processed/urban_dataset_clean.csv"
)

X = df.drop(
    columns=[
        "urban_risk_score"
    ]
)

y = df[
    "urban_risk_score"
]

# ----------------

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
)

# ----------------

model = joblib.load(
    "models/risk_model.pkl"
)

pred = (
    model
    .predict(
        X_test
    )
)

# ----------------

mae = (
    mean_absolute_error(
        y_test,
        pred
    )
)

r2 = (
    r2_score(
        y_test,
        pred
    )
)

# ----------------

report = pd.DataFrame({

    "Metric":[
        "MAE",
        "R2",
        "Model",
        "Dataset_Size",
        "Features"
    ],

    "Value":[
        round(
            mae,
            3
        ),

        round(
            r2,
            3
        ),

        "XGBoost",

        len(df),

        X.shape[1]
    ]
})

# ----------------

report.to_csv(

    "reports/model_metrics.csv",

    index=False
)

print()

print(
    report
)

print()

print(
    "Report Saved"
)