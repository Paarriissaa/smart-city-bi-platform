import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    r2_score
)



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



X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
)



model = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    random_state=42
)

model.fit(
    X_train,
    y_train
)



pred = model.predict(
    X_test
)



mae = mean_absolute_error(
    y_test,
    pred
)

r2 = r2_score(
    y_test,
    pred
)

print("\nResults")

print(
    f"MAE: {mae:.2f}"
)

print(
    f"R2: {r2:.3f}"
)



importance = pd.DataFrame({

    "feature":
    X.columns,

    "importance":
    model.feature_importances_

})

importance = (
    importance
    .sort_values(
        by="importance",
        ascending=False
    )
)

print(
    "\nFeature Importance:"
)

print(
    importance
)



os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    model,
    "models/risk_model.pkl"
)

print(
    "\nModel Saved"
)