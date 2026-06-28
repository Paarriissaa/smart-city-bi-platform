import pandas as pd
import numpy as np
import os



np.random.seed(42)

districts = 50
years = [2020, 2021, 2022, 2023, 2024]

rows = []



for district in range(1, districts + 1):

    base_population = np.random.randint(50000, 500000)

    for year in years:

        population = int(
            base_population *
            np.random.uniform(0.98, 1.03)
        )

        avg_income = np.random.randint(
            400,
            4000
        )

        traffic = np.random.randint(
            10,
            100
        )

        air_quality = np.random.randint(
            20,
            100
        )

        energy = np.random.randint(
            1000,
            15000
        )

        crime = np.random.randint(
            5,
            90
        )

        budget = np.random.randint(
            100000,
            2000000
        )

        transport = np.random.randint(
            20,
            100
        )

        satisfaction = np.random.randint(
            20,
            95
        )

        

        risk = (
            0.25 * crime
            +
            0.20 * traffic
            +
            0.20 * energy / 300
            +
            0.15 * (100 - air_quality)
            +
            0.10 * (100 - transport)
            +
            0.10 * (100 - satisfaction)
        )

        risk = max(
            0,
            min(
                100,
                round(risk)
            )
        )

        rows.append([
            district,
            year,
            population,
            avg_income,
            traffic,
            air_quality,
            energy,
            crime,
            budget,
            transport,
            satisfaction,
            risk
        ])



columns = [
    "district_id",
    "year",
    "population",
    "avg_income",
    "traffic_index",
    "air_quality",
    "energy_consumption",
    "crime_rate",
    "public_budget",
    "public_transport",
    "satisfaction_score",
    "urban_risk_score"
]

df = pd.DataFrame(
    rows,
    columns=columns
)



os.makedirs(
    "data/raw",
    exist_ok=True
)

path = "data/raw/urban_dataset_v1.csv"

df.to_csv(
    path,
    index=False
)

print("Dataset created")

print(df.head())

print("\nShape:", df.shape)