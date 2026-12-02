# Formula 1 Race Winner Prediction

A Python machine learning pipeline that fetches Formula 1 session and telemetry data via **FastF1**, preprocesses and cleans the dataset, and trains **Linear/Simple Regression** and **Random Forest** models to predict Grand Prix winners.

## Overview
- **Data Ingestion (`FastF1`):** Pulls official race results, qualifying/grid positions, lap times, and session metrics directly from the FastF1 API.
- **Data Cleaning & Preprocessing:** Handles missing/non-classified entries (DNFs, DNS, DSQ), standardizes driver/team and timing fields, and prepares model-ready features.
- **Modeling & Prediction:**
  - **Simple Regression:** Establishes a fast, interpretable baseline to model continuous race performance/time relationships.
  - **Random Forest:** Captures non-linear interactions across grid position, pace, and track/session features to rank and predict race winners.

## Tech Stack
- **Python**
- **FastF1** (F1 timing & telemetry data)
- **pandas / NumPy** (data cleaning & feature handling)
- **scikit-learn** (Regression & Random Forest models)

## Project Structure
```text
├── data/               # Cached FastF1 / processed datasets (optional)
├── src/                # Data fetching, cleaning, training, and prediction scripts
├── requirements.txt    # Project dependencies
└── README.md
