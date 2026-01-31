from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)  # allow requests from http://127.0.0.1:5500 etc.

model = joblib.load("travel_time_model.joblib")

@app.route("/")
def home():
    return "Travel time API is running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    df = pd.DataFrame([data])
    pred = model.predict(df)[0]
    return jsonify({"predicted_time": float(pred)})

if __name__ == "__main__":
    app.run(debug=True)
