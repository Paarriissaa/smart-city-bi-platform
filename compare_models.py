import pandas as pd

from sklearn.model_selection import (
    train_test_split
)

from sklearn.metrics import (
    mean_absolute_error,
    r2_score
)

from sklearn.linear_model import (
    LinearRegression
)

from sklearn.ensemble import (
    RandomForestRegressor
)

from xgboost import (
    XGBRegressor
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


models = {

    "Linear Regression":
    LinearRegression(),

    "Random Forest":
    RandomForestRegressor(
        n_estimators=300,
        random_state=42
    ),

    "XGBoost":
    XGBRegressor(
        n_estimators=300,
        random_state=42
    )
}

results = []



for name, model in models.items():

    model.fit(
        X_train,
        y_train
    )

    pred = model.predict(
        X_test
    )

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

    results.append([
        name,
        round(
            mae,
            3
        ),
        round(
            r2,
            3
        )
    ])


result_df = pd.DataFrame(

    results,

    columns=[
        "Model",
        "MAE",
        "R2"
    ]
)

print()

print(
    result_df
)

print()

best = (
    result_df
    .sort_values(
        "R2",
        ascending=False
    )
)

print(
    "Best Model:"
)

print(
    best.iloc[0]
)