"""
Exploratory Data Analysis for the HDI dataset.
Generates: distribution plots, strip plot, correlation heatmap, scatter plots.
Saves all figures into static/images/ so they can also be shown on the Flask home page.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

df = pd.read_csv("data/hdi_dataset.csv")

print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum())
print("\nSummary stats:\n", df.describe())

numeric_cols = ["Life_Expectancy", "Mean_Years_Schooling", "GNI_Per_Capita", "HDI_Score"]

# ---- 1. Distribution plots ----
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.flat, numeric_cols):
    sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#3b6fa0")
    ax.set_title(f"Distribution of {col}")
plt.tight_layout()
plt.savefig("static/images/distributions.png", dpi=130)
plt.close()

# ---- 2. Strip plot: GNI per capita vs HDI banding ----
df["HDI_Band"] = pd.cut(
    df["HDI_Score"], bins=[0, 0.55, 0.7, 0.8, 1.0],
    labels=["Low", "Medium", "High", "Very High"]
)
plt.figure(figsize=(9, 6))
sns.stripplot(data=df, x="HDI_Band", y="GNI_Per_Capita", hue="HDI_Band",
              palette="viridis", size=7, jitter=True, legend=False)
plt.title("GNI per Capita across HDI Development Bands")
plt.ylabel("GNI per Capita (PPP $)")
plt.xlabel("HDI Band")
plt.tight_layout()
plt.savefig("static/images/strip_plot.png", dpi=130)
plt.close()

# ---- 3. Correlation heatmap ----
plt.figure(figsize=(6.5, 5.5))
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True, cbar=True)
plt.title("Correlation Matrix of HDI Indicators")
plt.tight_layout()
plt.savefig("static/images/heatmap.png", dpi=130)
plt.close()

# ---- 4. Scatter plots vs HDI ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
features = ["Life_Expectancy", "Mean_Years_Schooling", "GNI_Per_Capita"]
for ax, col in zip(axes, features):
    sns.scatterplot(data=df, x=col, y="HDI_Score", ax=ax, color="#1f7a5c", alpha=0.75)
    ax.set_title(f"{col} vs HDI Score")
plt.tight_layout()
plt.savefig("static/images/scatter_plots.png", dpi=130)
plt.close()

print("\nAll EDA plots saved to static/images/")
