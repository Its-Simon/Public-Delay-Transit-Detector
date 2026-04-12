import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the dataset
df = pd.read_csv("TTC Bus Delay Data since 2025.csv")

# Strip whitespace from column names
df.columns = df.columns.str.strip()

# Print column names to verify
print("Columns in CSV:", df.columns.tolist())

# Rename columns safely
if 'Min Delay' in df.columns:
    df.rename(columns={'Min Delay': 'MinDelay'}, inplace=True)
if 'Min Gap' in df.columns:
    df.rename(columns={'Min Gap': 'MinGap'}, inplace=True)

# Fill missing values
df['Station'].fillna('Unknown', inplace=True)
df['Line'].fillna('Unknown', inplace=True)
df['Bound'].fillna('Unknown', inplace=True)

# Optional: Aggregate rare stations/lines
station_counts = df['Station'].value_counts()
rare_stations = station_counts[station_counts < 50].index
df['Station'] = df['Station'].replace(rare_stations, 'Other')

line_counts = df['Line'].value_counts()
rare_lines = line_counts[line_counts < 50].index
df['Line'] = df['Line'].replace(rare_lines, 'Other')

# Convert 'Date' and 'Time' to datetime
df['DateTime'] = pd.to_datetime(df['Date'].str[:10] + ' ' + df['Time'], format='%Y-%m-%d %H:%M')

# Extract time features
df['Hour'] = df['DateTime'].dt.hour
df['DayOfWeek'] = df['DateTime'].dt.dayofweek
df['Month'] = df['DateTime'].dt.month

# Create target column for delay classification
if 'MinDelay' in df.columns:
    df['is_delayed'] = (df['MinDelay'] > 5).astype(int)
else:
    raise ValueError("MinDelay column not found in CSV.")

# One-hot encode categorical variables
df = pd.get_dummies(df, columns=['Line', 'Station', 'Bound'], drop_first=True)

# Drop columns no longer needed and leaky features
drop_cols = ['_id', 'Date', 'Time', 'Code', 'Vehicle']  # keep MinDelay or MinGap for numeric info
for col in drop_cols:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

# Define features and target
X = df.drop('is_delayed', axis=1)

# Keep numeric and one-hot encoded features
X = X.select_dtypes(include=['number', 'uint8'])

y = df['is_delayed']

# Verify features
print("Features used for training:", X.columns.tolist())

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

# Feature importance
importances = model.feature_importances_
feature_names = X.columns
feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
print("Top 10 important features:")
for name, imp in feat_imp[:10]:
    print(f"{name}: {imp:.4f}")
