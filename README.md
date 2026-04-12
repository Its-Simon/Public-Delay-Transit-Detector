# Public Transit Delay Predictor (TTC)

A machine learning project that predicts TTC bus delay duration (in minutes) using historical transit delay records. The model is trained with route- and time-based features and saved for reuse in future deployments (e.g., a Flask web app).

## Overview
This project builds an end-to-end ML pipeline:
- Load and clean TTC Bus Delay data
- Engineer time-based features (hour, day of week, month)
- Encode categorical route/direction features
- Train a Random Forest regression model
- Evaluate performance using Mean Absolute Error (MAE)
- Save the trained model + encoders for inference

## Dataset
- Source: Toronto Open Data – TTC Bus Delay Data
- Format: CSV
- Key columns used:
  - `Date`, `Time`
  - `Line` (route), `Bound` (direction)
  - `Min Gap`
  - `Min Delay` (target)

Note: The dataset can contain extreme placeholder values (e.g., `999` minutes). These are filtered out to keep training realistic.

## Features
The model uses:
- `Line` (encoded)
- `Bound` (encoded)
- `Min Gap`
- `Hour`
- `DayOfWeek`
- `Month`

Target:
- `Min Delay` (minutes)

## Results
The model is evaluated using Mean Absolute Error (MAE), which measures the average prediction error in minutes.

Example output:
- `mean absolute error (minutes): ~2.0`

(Your exact MAE may vary slightly depending on the dataset version and filtering.)

## How to Run
1. Install dependencies:
   ```bash
   pip install pandas scikit-learn joblib
