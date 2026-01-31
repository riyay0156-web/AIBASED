import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import joblib

# 1. Load dataset
df = pd.read_csv("data.csv")

# 2. Split input and output
X = df.drop(columns=["Travel Time (min)"])
y = df["Travel Time (min)"]

# 3. Define column types
numeric_features = ["Distance (km)"]
categorical_features = [
    "City",
    "Traffic Level",
    "Time of Day",
    "Day Type",
    "Weather"
]

# 4. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# 5. Model (tuned for closer prediction)
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

# 6. Pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Train model
pipeline.fit(X_train, y_train)

# 9. Predict on test data
y_pred = pipeline.predict(X_test)

# 10. Accuracy (R2 Score)
accuracy = r2_score(y_test, y_pred)
print("Model Accuracy (R2 Score):", round(accuracy * 100, 2), "%")

# 11. Save model
joblib.dump(pipeline, "travel_time_model.pkl")

print("Model saved as travel_time_model.pkl")
