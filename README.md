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
