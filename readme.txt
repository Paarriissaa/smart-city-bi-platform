Business Intelligence Platform for Smart Cities

Predictive Analytics and Decision Making System for Urban Risk Assessment

Overview

This work provides a complete solution that is based on Business Intelligence and Machine Learning that can be used in urban decision making due to predictive analytics.

This platform creates and analyzes urban indicators, calculates urban risk scores, provides explanations of machine learning models, and supports interactive scenarios simulations by means of the dashboards.

Objectives
To build the urban analytics pipeline
To predict urban risk with machine learning
To support policy simulation and decision making
To provide explainable and interactive analytics
Features
Hybrid generation of urban datasets
Preprocessing pipeline
Feature engineering
Urban risk prediction
Explainable AI with SHAP
Interactive Streamlit dashboard
Scenario simulation
Policy-based decision making
Dataset

Dataset contains:

Population
Average Income
Traffic Index
Air Quality
Energy Consumption
Crime Rate
Public Budget
Public Transport
Satisfaction Score
Urban Risk Score

Records:

50 districts
5 years
250 records

Machine Learning Models

| Model             |   MAE |    R² |
| Linear Regression | 0.226 | 0.999 |
| Random Forest     | 2.968 | 0.835 |
| XGBoost           | 3.032 | 0.852 |


Final deployed model:

XGBoost

Note:

Linear Regression performed exceptionally well as there were some elements in the target variable that had been created using structures from the hybrid dataset.

Final Evaluation

| Metric | Score |
| MAE    | 2.657 |
| R²     | 0.882 |

Interpretation:

Average error in prediction ≈ 2.7
Explains ≈ 88% variation in urban risks

Tech Stack

Python
Pandas
NumPy
Scikit-Learn
XGBoost
SHAP
Plotly
Streamlit
Project Structure
data/
dashboard/
models/
reports/

generate_dataset.py
preprocess.py
train.py
compare_models.py
simulate.py
evaluate.py
explain.py
README.md

Run

python generate_dataset.py

python preprocess.py

python train.py

python evaluate.py

streamlit run app.py

features of the Dashboard

Risk monitoring
Scenario simulation
Impact assessment of policies
Interactive analysis

Future Improvements

Real-life data sets
Temporal forecasting
Cloud deployment
Geographic visualization

Development Note

AI tools were employed as a supplementary aid during brainstorming and debugging processes.

Project planning, development, testing, results, and documentation have been performed independently by the author.
