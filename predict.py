# predict.py
import pandas as pd
import joblib

model = joblib.load("travel_time_model.joblib")

new = pd.DataFrame([{
    "City": "Mumbai",
    "Distance (km)": 30,
    "Traffic Level": "High",
    "Time of Day": "Afternoon",
    "Day Type": "Weekday",
    "Weather": "fog",
}])

print("Predicted time (min):", model.predict(new)[0])
