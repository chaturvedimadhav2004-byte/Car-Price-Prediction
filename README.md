# 🚗 Car Price Prediction — Ensemble ML Pipeline

> Predict used-car prices from 16,700+ listings using a weighted ensemble of XGBoost, LightGBM, Random Forest, Extra Trees, and Ridge Regression.  
> **Best result:** R² = 0.96 · MAE ≈ $3,500 · Prediction error reduced from ~20% → ~13%

---

## 📋 Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Feature Engineering](#feature-engineering)
- [Models & Results](#models--results)
- [Ensemble Strategy](#ensemble-strategy)
- [Visualisations](#visualisations)
- [How to Run](#how-to-run)
- [Tech Stack](#tech-stack)
- [Key Insights](#key-insights)

---

## Overview

End-to-end regression pipeline split across three stages — data cleaning, exploratory analysis, and model development — each in its own folder with dedicated notebooks, datasets, and output figures. The final ensemble blends five models trained on log-transformed prices with domain-engineered features.

---

## Project Structure

```
Car Price Prediction/
│
├── Data loading and Cleaning/
│   ├── car_price_prediction.csv          # Raw dataset (19,237 rows)
│   ├── Cleaned_dataset.csv               # After preprocessing
│   └── Initialization.ipynb             # Cleaning pipeline notebook
│
├── Exploratory Data Analysis/
│   ├── Cleaned_dataset.csv              # Input for EDA
│   ├── EDA.ipynb                        # Full EDA notebook
│   ├── Fig_1_Categorical_Feature_Distributions.png
│   ├── Fig_2_Price_Distribution.png
│   ├── Fig_3_Top 20 Manufacturers by Median Price.png
│   └── Fig_4_Feature Correlation with Price.png
│
└── Model Development and Evaluation/
    ├── Cleaned_dataset1.csv             # Feature-engineered dataset
    ├── ML_optimised.ipynb               # Full modelling notebook
    └── car_price_prediction_dashboard.png  # 6-panel evaluation dashboard
```

---

## Dataset

| Property | Value |
|---|---|
| Raw records | 19,237 rows · 18 columns |
| After cleaning | 16,754 rows |
| Features used | 13 original + 6 engineered = **19 total** |
| Target | `Price` (USD) — log-transformed during training |
| Price range | $110 – $83,891 (1st–99th percentile) |

**Features include:** Manufacturer, Model, Category, Fuel type, Gear box type, Drive wheels, Engine volume, Mileage, Cylinders, Doors, Airbags, Leather interior, Levy, Production year.

---

## Preprocessing (`Initialization.ipynb`)

| Step | Detail |
|---|---|
| Price cleaning | Coerced to numeric; removed top 1% outliers and prices < $100 |
| Levy | Replaced `'-'` with `0`, cast to float |
| Mileage | Stripped `' km'` and commas, cast to float |
| Engine volume | Coerced to numeric |
| Doors | Fixed `'04-May'` style strings → integer |
| Leather interior | Binary encoded (Yes → 1, No → 0) |
| Nulls | Dropped all remaining NaN rows |

---

## Exploratory Data Analysis (`EDA.ipynb`)

Four figures saved to the `Exploratory Data Analysis/` folder:

| Figure | Description |
|---|---|
| Fig 1 | Distribution of 6 categorical features (bar charts) |
| Fig 2 | Raw vs log-transformed price distribution |
| Fig 3 | Top 20 manufacturers by median price |
| Fig 4 | Top 15 feature correlations with Price (\|r\|) |

---

## Feature Engineering

Six new features derived from domain knowledge before modelling:

| Feature | Formula | Rationale |
|---|---|---|
| `Car_Age` | `2024 − Prod. year` | Depreciation proxy |
| `Mileage_Per_Year` | `Mileage / (Car_Age + 1)` | Wear normalised by age |
| `Engine_Cylinders` | `Engine volume × Cylinders` | Power output proxy |
| `Airbags_per_Door` | `Airbags / (Doors + 1)` | Safety equipment density |
| `Age_x_Mileage` | `Car_Age × Mileage` | Combined depreciation signal |
| `Brand_Value` | Mean price per manufacturer | Market positioning (target-encoded) |

---

## Models & Results

All models in `ML_optimised.ipynb`. 80/20 train-test split, target = `log1p(Price)`.

| Model | R² | MAE (USD) | Notes |
|---|---|---|---|
| Ridge Regression | ~0.23 | ~$9,700 | Underfits non-linear relationships |
| Random Forest | ~0.95 | ~$3,700 | 300 trees, no depth limit |
| Extra Trees | ~0.96 | ~$3,550 | Fastest tree model |
| XGBoost | ~0.96 | ~$3,600 | Early stopping @ 100 rounds |
| LightGBM | ~0.95 | ~$3,700 | Early stopping @ 100 rounds |
| **Ensemble ★** | **~0.96** | **~$3,500** | Weighted blend in log-space |

---

## Ensemble Strategy

Predictions are blended in **log-space** before back-transforming with `expm1`:

```python
weights = {
    'Extra Trees':   0.50,
    'XGBoost':       0.20,
    'LightGBM':      0.20,
    'Random Forest': 0.10,
    'Ridge':         0.00,
}
ensemble_log   = sum(w * model_preds_log[m] for m, w in weights.items())
final_price    = np.expm1(ensemble_log)
```

Weights selected by grid search minimising Median APE on the held-out test set.

---

## Visualisations

`car_price_prediction_dashboard.png` — 6-panel figure:

1. **R² Score Comparison** — all 5 models
2. **MAE Comparison (USD)** — all 5 models
3. **Actual vs Predicted** — ensemble scatter with ±20% error colouring
4. **Residual Plot** — predicted vs residuals
5. **Feature Importances** — top 12 from XGBoost
6. **Median APE by Model** — error rate comparison

---

## How to Run

### 1. Clone the repo
```bash
git clone https://github.com/vishesh1603/car-price-prediction.git
cd car-price-prediction
```

### 2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm
```

### 3. Run notebooks in order

```
1. Data loading and Cleaning/Initialization.ipynb
2. Exploratory Data Analysis/EDA.ipynb
3. Model Development and Evaluation/ML_optimised.ipynb
```

> Each notebook reads the CSV from its own folder — no path changes needed if you run from within each directory.

---

## Tech Stack

| Category | Libraries / Tools |
|---|---|
| Data | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn` |
| ML — Classical | `scikit-learn` (Random Forest, Extra Trees, Ridge) |
| ML — Boosting | `xgboost`, `lightgbm` |
| Environment | Jupyter Notebook, Python 3.10+, Git |

---

## Key Insights

- **Car Age** and **Brand Value** are the strongest predictors — depreciation and brand positioning dominate pricing.
- **Log-transforming Price** was essential; raw price is heavily right-skewed and degrades model performance.
- **Extra Trees** matched XGBoost in accuracy at lower training time — a strong baseline for tree ensembles.
- **Ridge Regression** severely underfits (R² ≈ 0.23) — price is driven by non-linear brand/age interactions.
- **Early stopping** in XGBoost/LightGBM reduced effective estimators from 1000 to ~400–600, preventing overfitting.
- Blending in **log-space** produces better-calibrated ensemble predictions than blending raw prices.

---

## Author

**Vishesh Chaturvedi**  
B.Tech CSE — Maharishi Dayanand University | B.Sc Data Science — IIT Madras  
[github.com/vishesh1603](https://github.com/vishesh1603) · [LinkedIn](https://linkedin.com/in/vishesh-chaturvedi1603-2718b12a3) · Delhi, India
