import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt


df = pd.read_csv(
    "data/processed/urban_dataset_clean.csv"
)

X = df.drop(
    columns=[
        "urban_risk_score"
    ]
)

model = joblib.load(
    "models/risk_model.pkl"
)


explainer = shap.TreeExplainer(
    model
)

values = explainer.shap_values(
    X
)


shap.summary_plot(
    values,
    X,
    show=True
)

plt.show()