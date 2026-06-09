## Setup

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/house-price-prediction.git
cd house-price-prediction
```

### 2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 3. Download the dataset
- Go to [kaggle.com/competitions/house-prices-advanced-regression-techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- Click **Join Competition** → **Data** tab → download `train.csv`
- Place `train.csv` in the project folder

### 4. Run the script
```bash
python house_price.py
```

## What the Script Does

| Step | Description |
|------|-------------|
| 1 | Load data and inspect shape, dtypes, missing values |
| 2 | Data cleaning — drop high-missing columns, fill nulls, remove outliers |
| 3 | Feature engineering — TotalBath, TotalSF, HouseAge, RemodAge |
| 4 | EDA — correlation analysis, key statistics |
| 5 | Feature selection — 15 most relevant features |
| 6 | Train 3 models — Linear, Ridge, Lasso Regression |
| 7 | Evaluate — MAE, RMSE, R² Score, Cross Validation |
| 8 | Visualize — 7 plots saved as PNG |
| 9 | Predict a custom house price |

## Features Used

| Feature | Description |
|---------|-------------|
| GrLivArea | Above ground living area (sqft) |
| TotalSF | Total square footage (basement + floors) |
| TotalBath | Total bathrooms (full + half) |
| BedroomAbvGr | Number of bedrooms above ground |
| FullBath | Full bathrooms |
| HalfBath | Half bathrooms |
| OverallQual | Overall material and finish quality (1–10) |
| OverallCond | Overall condition rating (1–10) |
| GarageCars | Garage capacity (number of cars) |
| GarageArea | Garage area (sqft) |
| HouseAge | Age of house at time of sale |
| RemodAge | Years since last remodel |
| TotRmsAbvGrd | Total rooms above ground |
| Fireplaces | Number of fireplaces |
| LotArea | Lot size (sqft) |

## Results

| Model | MAE | RMSE | R² Score |
|-------|-----|------|----------|
| Linear Regression | ~$20,000 | ~$30,000 | ~0.85 |
| Ridge Regression | ~$20,000 | ~$30,000 | ~0.85 |
| Lasso Regression | ~$21,000 | ~$31,000 | ~0.84 |

> Note: Results may vary slightly depending on random seed and data split.

## Plots Generated

| File | Description |
|------|-------------|
| plot1_price_distribution.png | SalePrice original vs log transformed |
| plot2_correlation_heatmap.png | Correlation of top 12 features with price |
| plot3_feature_relationships.png | Scatter plots of key features vs price |
| plot4_actual_vs_predicted.png | Actual vs predicted price comparison |
| plot5_residuals.png | Residual analysis and error distribution |
| plot6_coefficients.png | Feature coefficients (impact on price) |
| plot7_model_comparison.png | MAE, RMSE, R² comparison across models |

## Key Findings

- **OverallQual** is the strongest predictor of house price
- **GrLivArea** (living area sqft) has a strong positive correlation with price
- **HouseAge** negatively impacts price — newer houses sell for more
- **TotalBath** and **GarageCars** both positively influence price
- Linear Regression and Ridge Regression perform similarly on this dataset
- Residuals are approximately normally distributed — model assumptions are met

## Libraries Used

- `pandas` — data loading and cleaning
- `numpy` — numerical operations
- `matplotlib` — base plotting
- `seaborn` — heatmaps and styled charts
- `scikit-learn` — model training, evaluation, scaling
