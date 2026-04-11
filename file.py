import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
import joblib

print("script started")

# load data
df = pd.read_csv("TTC Bus Delay Data since 2025.csv", encoding="latin1")
print("data loaded:", df.shape)

# create time-based features
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# parse time in a flexible way (handles hh:mm, hh:mm:ss, am/pm)
df["Hour"] = pd.to_datetime(df["Time"].astype(str), errors="coerce").dt.hour

df["DayOfWeek"] = df["Date"].dt.dayofweek
df["Month"] = df["Date"].dt.month

# make sure target is numeric
df["Min Delay"] = pd.to_numeric(df["Min Delay"], errors="coerce")

# drop rows where target is missing
df = df.dropna(subset=["Min Delay"])

# remove placeholder/extreme values (ttc sometimes uses 999)
df = df[df["Min Delay"] <= 120]

# encode categorical columns
le_line = LabelEncoder()
le_bound = LabelEncoder()

df["Line"] = le_line.fit_transform(df["Line"].astype(str))
df["Bound"] = le_bound.fit_transform(df["Bound"].astype(str))

# select features and target
features = ["Line", "Bound", "Min Gap", "Hour", "DayOfWeek", "Month"]
target = "Min Delay"

# make numeric features numeric
df["Min Gap"] = pd.to_numeric(df["Min Gap"], errors="coerce")

# fill missing feature values (so we don't wipe the dataset)
df["Min Gap"] = df["Min Gap"].fillna(df["Min Gap"].median())
df["Hour"] = df["Hour"].fillna(df["Hour"].median())
df["DayOfWeek"] = df["DayOfWeek"].fillna(df["DayOfWeek"].median())
df["Month"] = df["Month"].fillna(df["Month"].median())

# final dataframe
df = df[features + [target]].dropna()
print("after cleaning:", df.shape)

# quick check
print("delay stats:\n", df[target].describe())

# split data
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# train model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# evaluate model
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)

print("mean absolute error (minutes):", round(mae, 2))

# save model and encoders
joblib.dump(model, "delay_predictor_model.pkl")
joblib.dump(le_line, "line_encoder.pkl")
joblib.dump(le_bound, "bound_encoder.pkl")

print("model and encoders saved")
