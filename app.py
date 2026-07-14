"""
HDI Predictor - Flask Web Application
Loads the trained Linear Regression model and serves:
  - Home page (project intro + EDA visuals)
  - Prediction page (user input form)
  - Result page (prediction output)
"""
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# ---- Load model + metadata ----
with open("model/hdi_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/metadata.pkl", "rb") as f:
    metadata = pickle.load(f)


def classify_hdi(score: float) -> str:
    if score >= 0.8:
        return "Very High Human Development"
    elif score >= 0.7:
        return "High Human Development"
    elif score >= 0.55:
        return "Medium Human Development"
    else:
        return "Low Human Development"


@app.route("/")
def home():
    return render_template("index.html", metadata=metadata)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    error = None
    form_values = {"life_expectancy": "", "schooling": "", "gni": ""}

    if request.method == "POST":
        try:
            life_expectancy = float(request.form["life_expectancy"])
            schooling = float(request.form["schooling"])
            gni = float(request.form["gni"])

            form_values = {
                "life_expectancy": life_expectancy,
                "schooling": schooling,
                "gni": gni,
            }

            if not (0 < life_expectancy <= 100):
                raise ValueError("Life expectancy must be between 0 and 100 years.")
            if not (0 <= schooling <= 25):
                raise ValueError("Mean years of schooling must be between 0 and 25.")
            if gni < 0:
                raise ValueError("GNI per capita cannot be negative.")

            X_new = pd.DataFrame(
                [[life_expectancy, schooling, gni]],
                columns=["Life_Expectancy", "Mean_Years_Schooling", "GNI_Per_Capita"],
            )
            prediction = model.predict(X_new)[0]
            prediction = float(np.clip(prediction, 0, 1))

            result = {
                "score": round(prediction, 3),
                "category": classify_hdi(prediction),
            }
        except (ValueError, KeyError) as e:
            error = str(e) if isinstance(e, ValueError) else "Please fill in all fields with valid numbers."

    return render_template(
        "predict.html", result=result, error=error, form_values=form_values, metadata=metadata
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
