# ================================================================
#  House Price Prediction — Linear Regression Model
#  Dataset: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques
# ================================================================

# ── 1. IMPORTS ──────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as mticker
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ── 2. LOAD DATA ────────────────────────────────────────────────
# Download train.csv from Kaggle and place it in the same folder

df = pd.read_csv("train.csv")

print("=" * 60)
print("  HOUSE PRICE PREDICTION — LINEAR REGRESSION")
print("=" * 60)
print(f"\nDataset shape  : {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nColumn info:")
print(df.info())
print(f"\nBasic statistics:\n{df.describe()}")


# ── 3. DATA CLEANING ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 1 — DATA CLEANING")
print("=" * 60)

# Missing value audit
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_report = pd.DataFrame({
    "Missing Count": missing,
    "Missing %"    : missing_pct
}).query("`Missing Count` > 0").sort_values("Missing %", ascending=False)

print(f"\nMissing value report:\n{missing_report}")

# Drop columns with more than 40% missing
drop_cols = missing_pct[missing_pct > 40].index.tolist()
df.drop(columns=drop_cols, inplace=True)
print(f"\n✔ Dropped high-missing columns: {drop_cols}")

# Fill numeric missing with median
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())
print(f"✔ Filled numeric nulls with median")

# Fill categorical missing with mode
cat_cols = df.select_dtypes(include="object").columns
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)
print(f"✔ Filled categorical nulls with mode")

# Remove outliers in SalePrice using IQR
Q1 = df["SalePrice"].quantile(0.25)
Q3 = df["SalePrice"].quantile(0.75)
IQR = Q3 - Q1
before = len(df)
df = df[~((df["SalePrice"] < (Q1 - 3 * IQR)) |
          (df["SalePrice"] > (Q3 + 3 * IQR)))]
print(f"✔ Removed {before - len(df)} outliers from SalePrice")
print(f"\nNull values remaining: {df.isnull().sum().sum()}")
print(f"Final shape: {df.shape}")


# ── 4. FEATURE ENGINEERING ───────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 2 — FEATURE ENGINEERING")
print("=" * 60)

# Total bathrooms
df["TotalBath"] = (df["FullBath"] +
                   df["HalfBath"] * 0.5 +
                   df["BsmtFullBath"] +
                   df["BsmtHalfBath"] * 0.5)

# Total square footage
df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]

# House age at time of sale
df["HouseAge"] = df["YrSold"] - df["YearBuilt"]

# Remodel age
df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]

# Price per sqft (for EDA only — not used in model)
df["PricePerSF"] = df["SalePrice"] / df["GrLivArea"].replace(0, np.nan)

print("New features created:")
for f in ["TotalBath","TotalSF","HouseAge","RemodAge","PricePerSF"]:
    print(f"  • {f}")


# ── 5. EDA ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 3 — EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print(f"\nSalePrice stats:")
print(df["SalePrice"].describe())

print(f"\nCorrelation with SalePrice (top 15):")
corr_with_price = df[num_cols].corr()["SalePrice"].abs().sort_values(ascending=False)
print(corr_with_price.head(15))

print(f"\nKey feature stats:")
key = ["GrLivArea","TotalSF","TotalBath","BedroomAbvGr",
       "FullBath","HouseAge","OverallQual"]
print(df[key].describe().round(2))


# ── 6. SELECT FEATURES FOR MODEL ────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 4 — FEATURE SELECTION")
print("=" * 60)

# Core features: square footage, bedrooms, bathrooms + strong correlators
features = [
    "GrLivArea",       # Above ground living area sqft
    "TotalSF",         # Total square footage
    "TotalBath",       # Total bathrooms
    "BedroomAbvGr",    # Bedrooms above ground
    "FullBath",        # Full bathrooms
    "HalfBath",        # Half bathrooms
    "OverallQual",     # Overall quality rating
    "OverallCond",     # Overall condition rating
    "GarageCars",      # Garage capacity
    "GarageArea",      # Garage area sqft
    "HouseAge",        # Age of house
    "RemodAge",        # Age since remodel
    "TotRmsAbvGrd",    # Total rooms above ground
    "Fireplaces",      # Number of fireplaces
    "LotArea",         # Lot size sqft
]

# Keep only features that exist in dataset
features = [f for f in features if f in df.columns]
print(f"\nFeatures selected ({len(features)}):")
for f in features:
    print(f"  • {f}")

X = df[features]
y = df["SalePrice"]

print(f"\nX shape: {X.shape}")
print(f"y shape: {y.shape}")


# ── 7. TRAIN / TEST SPLIT ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTrain size : {X_train.shape[0]}")
print(f"Test size  : {X_test.shape[0]}")

# Scale features
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ── 8. TRAIN MODELS ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 5 — TRAINING MODELS")
print("=" * 60)

models = {
    "Linear Regression" : LinearRegression(),
    "Ridge Regression"  : Ridge(alpha=10),
    "Lasso Regression"  : Lasso(alpha=10),
}

results = {}

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred  = model.predict(X_test_sc)
    y_pred  = np.maximum(y_pred, 0)   # no negative prices

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    cv   = cross_val_score(model, X_train_sc, y_train,
                           cv=5, scoring="r2")

    results[name] = {
        "model"  : model,
        "y_pred" : y_pred,
        "MAE"    : mae,
        "RMSE"   : rmse,
        "R2"     : r2,
        "CV_Mean": cv.mean(),
        "CV_Std" : cv.std()
    }

    print(f"\n── {name} ──")
    print(f"  MAE      : ${mae:,.0f}")
    print(f"  RMSE     : ${rmse:,.0f}")
    print(f"  R² Score : {r2:.4f}")
    print(f"  CV R²    : {cv.mean():.4f} ± {cv.std():.4f}")

# Best model = highest R²
best_name = max(results, key=lambda k: results[k]["R2"])
best      = results[best_name]
print(f"\n✔ Best model: {best_name} (R² = {best['R2']:.4f})")


# ── 9. VISUALIZATIONS ────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 6 — SAVING PLOTS")
print("=" * 60)

lr_pred = results["Linear Regression"]["y_pred"]
lr_model = results["Linear Regression"]["model"]


# ── Plot 1: SalePrice distribution
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("SalePrice Distribution", fontsize=13, fontweight="bold")

axes[0].hist(df["SalePrice"], bins=50, color="#3266ad",
             edgecolor="white", linewidth=0.4)
axes[0].set_title("SalePrice (original)")
axes[0].set_xlabel("Price ($)")
axes[0].set_ylabel("Count")
axes[0].xaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}k")
    if hasattr(mticker, 'FuncFormatter') else mticker.ScalarFormatter()
)

axes[1].hist(np.log1p(df["SalePrice"]), bins=50, color="#1D9E75",
             edgecolor="white", linewidth=0.4)
axes[1].set_title("SalePrice (log transformed — more normal)")
axes[1].set_xlabel("Log(Price)")
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.savefig("plot1_price_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved: plot1_price_distribution.png")


# ── Plot 2: Correlation heatmap (top features)
top_feats = corr_with_price.head(12).index.tolist()
corr_top  = df[top_feats].corr()

plt.figure(figsize=(11, 8))
sns.heatmap(corr_top, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, square=True, linewidths=0.5,
            cbar_kws={"shrink": 0.8})
plt.title("Correlation Matrix — Top 12 Features", fontsize=13,
          fontweight="bold")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("plot2_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved: plot2_correlation_heatmap.png")


# ── Plot 3: Key relationships with SalePrice
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle("Key Features vs SalePrice", fontsize=13,
             fontweight="bold")

pairs = [
    ("GrLivArea",    "Living Area (sqft)"),
    ("TotalSF",      "Total Square Footage"),
    ("TotalBath",    "Total Bathrooms"),
    ("BedroomAbvGr", "Bedrooms Above Ground"),
    ("OverallQual",  "Overall Quality (1–10)"),
    ("HouseAge",     "House Age (years)"),
]

colors = ["#3266ad","#1D9E75","#BA7517","#E24B4A","#533AB7","#63991e"]

for ax, (col, label), color in zip(axes.flat, pairs, colors):
    ax.scatter(df[col], df["SalePrice"], alpha=0.3, s=10, color=color)
    # Trend line
    z = np.polyfit(df[col].fillna(0), df["SalePrice"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df[col].min(), df[col].max(), 100)
    ax.plot(x_line, p(x_line), "r--", linewidth=1.5, label="Trend")
    ax.set_xlabel(label)
    ax.set_ylabel("Sale Price ($)")
    ax.set_title(f"{label} vs Price")
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k")
    )
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("plot3_feature_relationships.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved: plot3_feature_relationships.png")


# ── Plot 4: Actual vs Predicted
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Actual vs Predicted Prices", fontsize=13,
             fontweight="bold")

for ax, (name, res) in zip(axes, list(results.items())[:2]):
    ax.scatter(y_test, res["y_pred"], alpha=0.4, s=15, color="#3266ad")
    min_val = min(y_test.min(), res["y_pred"].min())
    max_val = max(y_test.max(), res["y_pred"].max())
    ax.plot([min_val, max_val], [min_val, max_val],
            "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Price ($)")
    ax.set_ylabel("Predicted Price ($)")
    ax.set_title(f"{name}\nR² = {res['R2']:.4f}")
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k")
    )
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k")
    )
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("plot4_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved: plot4_actual_vs_predicted.png")


# ── Plot 5: Residuals plot
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Residuals Analysis (Linear Regression)",
             fontsize=13, fontweight="bold")

residuals = y_test - lr_pred

axes[0].scatter(lr_pred, residuals, alpha=0.4, s=15, color="#3266ad")
axes[0].axhline(0, color="red", linestyle="--", linewidth=1.5)
axes[0].set_xlabel("Predicted Price ($)")
axes[0].set_ylabel("Residual ($)")
axes[0].set_title("Residuals vs Predicted")
axes[0].xaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k")
)

axes[1].hist(residuals, bins=40, color="#1D9E75",
             edgecolor="white", linewidth=0.4)
axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5)
axes[1].set_xlabel("Residual ($)")
axes[1].set_ylabel("Count")
axes[1].set_title("Residual Distribution")

plt.tight_layout()
plt.savefig("plot5_residuals.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved: plot5_residuals.png")


# ── Plot 6: Feature coefficients
coefs = pd.Series(lr_model.coef_, index=features).sort_values()

plt.figure(figsize=(10, 6))
colors_coef = ["#E24B4A" if v < 0 else "#3266ad" for v in coefs.values]
plt.barh(coefs.index, coefs.values, color=colors_coef)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Coefficient Value (scaled)")
plt.title("Linear Regression — Feature Coefficients",
          fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("plot6_coefficients.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved: plot6_coefficients.png")


# ── Plot 7: Model comparison
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Model Comparison", fontsize=13, fontweight="bold")

model_names = list(results.keys())
maes  = [results[m]["MAE"]  for m in model_names]
rmses = [results[m]["RMSE"] for m in model_names]
r2s   = [results[m]["R2"]   for m in model_names]

axes[0].bar(model_names, maes, color=["#3266ad","#1D9E75","#BA7517"])
axes[0].set_title("MAE (lower = better)")
axes[0].set_ylabel("MAE ($)")
axes[0].tick_params(axis="x", rotation=15)
for i, v in enumerate(maes):
    axes[0].text(i, v + 200, f"${v:,.0f}", ha="center", fontsize=9)

axes[1].bar(model_names, rmses, color=["#3266ad","#1D9E75","#BA7517"])
axes[1].set_title("RMSE (lower = better)")
axes[1].set_ylabel("RMSE ($)")
axes[1].tick_params(axis="x", rotation=15)
for i, v in enumerate(rmses):
    axes[1].text(i, v + 200, f"${v:,.0f}", ha="center", fontsize=9)

axes[2].bar(model_names, r2s, color=["#3266ad","#1D9E75","#BA7517"])
axes[2].set_title("R² Score (higher = better)")
axes[2].set_ylabel("R²")
axes[2].set_ylim(0, 1)
axes[2].tick_params(axis="x", rotation=15)
for i, v in enumerate(r2s):
    axes[2].text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig("plot7_model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved: plot7_model_comparison.png")


# ── 10. PREDICT A CUSTOM HOUSE ───────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 7 — PREDICT A CUSTOM HOUSE PRICE")
print("=" * 60)

# Example house: 1500 sqft, 3 bed, 2 bath
custom_house = pd.DataFrame([{
    "GrLivArea"    : 1500,
    "TotalSF"      : 2000,
    "TotalBath"    : 2.0,
    "BedroomAbvGr" : 3,
    "FullBath"     : 2,
    "HalfBath"     : 0,
    "OverallQual"  : 6,
    "OverallCond"  : 5,
    "GarageCars"   : 2,
    "GarageArea"   : 400,
    "HouseAge"     : 20,
    "RemodAge"     : 10,
    "TotRmsAbvGrd" : 7,
    "Fireplaces"   : 1,
    "LotArea"      : 8000,
}])

custom_house = custom_house[features]
custom_scaled = scaler.transform(custom_house)
predicted_price = lr_model.predict(custom_scaled)[0]

print(f"\nCustom house details:")
print(f"  Living area  : 1,500 sqft")
print(f"  Total SF     : 2,000 sqft")
print(f"  Bedrooms     : 3")
print(f"  Bathrooms    : 2")
print(f"  Overall qual : 6/10")
print(f"  House age    : 20 years")
print(f"\n  ➜ Predicted price : ${predicted_price:,.0f}")


# ── 11. FINAL SUMMARY ────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL SUMMARY")
print("=" * 60)
for name, res in results.items():
    print(f"\n  {name}")
    print(f"    MAE      : ${res['MAE']:,.0f}")
    print(f"    RMSE     : ${res['RMSE']:,.0f}")
    print(f"    R²       : {res['R2']:.4f}")
    print(f"    CV R²    : {res['CV_Mean']:.4f} ± {res['CV_Std']:.4f}")

print(f"\n  Best model : {best_name}")
print(f"  Top feature by correlation: {corr_with_price.index[1]}")
print(f"\n✔ All 7 plots saved. Script complete.")
print("=" * 60)