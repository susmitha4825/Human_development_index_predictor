"""
Preprocessing + Model Training for the HDI Predictor project.

Steps:
1. Load dataset
2. Handle missing values (fill with mean)
3. Label-encode the Country column (kept as a reference feature, not used for prediction
   since new/unseen countries must also be predictable — but we still demonstrate encoding
   as required by the project spec)
4. Select dependent (HDI_Score) and independent variables
   (Life_Expectancy, Mean_Years_Schooling, GNI_Per_Capita)
5. Train/test split
6. Train Linear Regression model
7. Evaluate (R^2, MAE, RMSE)
8. Save model + scaler with pickle
"""
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---- 1. Load dataset ----
df = pd.read_csv("data/hdi_dataset.csv")

# ---- 2. Handle missing values: fill numeric NaNs with column mean ----
numeric_cols = ["Life_Expectancy", "Mean_Years_Schooling", "GNI_Per_Capita"]
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

print("Missing values after filling:\n", df[numeric_cols + ["HDI_Score"]].isna().sum())

# ---- 3. Label encode Country (kept for reference / potential future use) ----
le = LabelEncoder()
df["Country_Encoded"] = le.fit_transform(df["Country"])

# ---- 4. Select dependent / independent variables ----
X = df[["Life_Expectancy", "Mean_Years_Schooling", "GNI_Per_Capita"]]
y = df["HDI_Score"]

# ---- 5. Train/test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---- 6. Train Linear Regression model ----
model = LinearRegression()
model.fit(X_train, y_train)

# ---- 7. Evaluate ----
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n--- Model Performance ---")
print(f"R-Squared     : {r2:.4f}")
print(f"MAE           : {mae:.4f}")
print(f"RMSE          : {rmse:.4f}")
print("\nCoefficients:")
for feat, coef in zip(X.columns, model.coef_):
    print(f"  {feat}: {coef:.6f}")
print(f"Intercept: {model.intercept_:.6f}")

# ---- 8. Save model (and label encoder, for completeness) with pickle ----
with open("model/hdi_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

# Save some metadata (feature ranges) so the Flask app can validate input sensibly
metadata = {
    "features": list(X.columns),
    "r2_score": r2,
    "mae": mae,
    "rmse": rmse,
    "n_countries": len(df),
    "feature_ranges": {
        "Life_Expectancy": [float(df.Life_Expectancy.min()), float(df.Life_Expectancy.max())],
        "Mean_Years_Schooling": [float(df.Mean_Years_Schooling.min()), float(df.Mean_Years_Schooling.max())],
        "GNI_Per_Capita": [float(df.GNI_Per_Capita.min()), float(df.GNI_Per_Capita.max())],
    },
}
with open("model/metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)

print("\nModel, label encoder, and metadata saved to model/")
