import pandas as pd
import numpy as np
import os



path = "data/raw/urban_dataset_v1.csv"

df = pd.read_csv(path)

print("\nDataset Loaded")
print(df.shape)



print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistics:")
print(df.describe())



before = len(df)

df = df.drop_duplicates()

after = len(df)

print(
    f"\nRemoved {before-after} duplicates"
)



df["budget_per_person"] = (
    df["public_budget"]
    /
    df["population"]
)

df["transport_efficiency"] = (
    df["public_transport"]
    *
    df["satisfaction_score"]
    /
    100
)

df["crime_income_ratio"] = (
    df["crime_rate"]
    /
    df["avg_income"]
)



df["crime_income_ratio"] = (
    df["crime_income_ratio"]
    .clip(
        lower=0,
        upper=1
    )
)



os.makedirs(
    "data/processed",
    exist_ok=True
)

save_path = (
    "data/processed/"
    "urban_dataset_clean.csv"
)

df.to_csv(
    save_path,
    index=False
)

print("\nSaved")

print(
    "\nFinal Shape:",
    df.shape
)

print(
    "\nPreview:"
)

print(
    df.head()
)