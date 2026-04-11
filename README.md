<<<<<<< HEAD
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
=======
# 🚍 Public Delay Transit Detector

A machine learning-powered system that predicts urban bus delays using historical Toronto Transit Commission (TTC) data. The project leverages a **Random Forest Classifier** trained on over **40,000 records** and is deployed through a **Flask web application**, enabling users to receive real-time delay predictions based on route and time information.

---

## 📌 Overview

Public transit delays can significantly impact commuters’ daily schedules. This project aims to predict whether a TTC bus will experience a **significant delay** (greater than 5 minutes) by analyzing historical transit data and extracting meaningful temporal and route-based features.

The system performs end-to-end data processing, model training, evaluation, and deployment through an interactive web interface.

---

## 📊 Dataset

The dataset consists of historical TTC bus delay records with the following key attributes:

| Column | Description |
|-------|-------------|
| `_id` | Unique identifier for each record |
| `Date` | Date of the incident |
| `Time` | Time of the incident |
| `Line` | Bus route name and number |
| `Day` | Day of the week |
| `Station` | Location of the delay |
| `Code` | Incident code |
| `Min Delay` | Delay duration in minutes |
| `Min Gap` | Gap between buses |
| `Bound` | Direction of travel (N, S, E, W) |
| `Vehicle` | Vehicle identifier |

### 🎯 Target Variable

A binary classification target is created to indicate significant delays:

```python
df['is_delayed'] = (df['MinDelay'] > 5).astype(int)
>>>>>>> 8b5b7cbcc321b3c51d03b4d66a97494c6ec30619
