# EstateIQ — House Price Intelligence

> A professional, data-driven house price prediction web application powered by Multiple Linear Regression and Streamlit.

---

## 📋 Project Overview

**EstateIQ** estimates residential property values in King County, Washington, USA using a Machine Learning model trained on real historical sale records. It is designed as a portfolio-quality beginner Data Science project, covering the full workflow from raw data to a polished, interactive web application.

---

## 🎯 Problem Statement

Can we accurately estimate a residential property's sale price using publicly available features such as living area, number of bedrooms, location, and property condition?

This application answers that question using a **Multiple Linear Regression** model trained on 4,548 cleaned King County house sale records.

---

## 📦 Dataset

| Attribute         | Value                                         |
|-------------------|-----------------------------------------------|
| Source            | King County, WA House Sales (2014–2015)       |
| Original file     | `data/data.csv`                               |
| Original rows     | 4,600                                         |
| Cleaned rows      | 4,548                                         |
| Target variable   | `price` (USD — sale price of the property)    |
| Currency          | US Dollars (USD)                              |

### Dataset Columns

| Column          | Type        | Description                                              |
|-----------------|-------------|----------------------------------------------------------|
| `price`         | float       | **Target** — actual sale price in USD                    |
| `bedrooms`      | float       | Number of bedrooms                                       |
| `bathrooms`     | float       | Number of bathrooms (fractions are common)               |
| `sqft_living`   | int         | Interior living area in square feet                      |
| `sqft_lot`      | int         | Total lot/land size in square feet                       |
| `floors`        | float       | Number of floors                                         |
| `waterfront`    | int         | 1 = waterfront property, 0 = not                         |
| `view`          | int         | View quality rating: 0 (none) to 4 (excellent)           |
| `condition`     | int         | Property condition: 1 (poor) to 5 (excellent)            |
| `sqft_above`    | int         | Above-grade living area (sq ft)                          |
| `sqft_basement` | int         | Finished basement area (sq ft)                           |
| `yr_built`      | int         | Year the property was originally constructed             |
| `yr_renovated`  | int         | Year of last renovation (0 = never renovated)            |
| `city`          | string      | City or area name                                        |
| `date`          | string      | Sale date — **dropped** (not used as a feature)          |
| `street`        | string      | Street address — **dropped** (identifier)                |
| `statezip`      | string      | State + ZIP code — **dropped** (redundant with city)     |
| `country`       | string      | Country — **dropped** (all values are "USA")             |

### Engineered Feature

| Feature         | Description                                                                    |
|-----------------|--------------------------------------------------------------------------------|
| `was_renovated` | Binary: 1 if `yr_renovated > 0`, else 0. Replaces the raw `yr_renovated` column.|

---

## 🛠️ Technologies Used

| Tool / Library | Purpose                                       |
|----------------|-----------------------------------------------|
| Python 3.11    | Core language                                 |
| Streamlit      | Interactive web application framework         |
| Pandas         | Data loading, cleaning, manipulation          |
| NumPy          | Numerical operations                          |
| Scikit-learn   | ML pipeline, preprocessing, LinearRegression  |
| Plotly         | Interactive charts and visualisations         |
| Joblib         | Saving and loading the trained pipeline       |

---

## 🤖 Machine Learning Workflow

1. **Load & Inspect**: Read `data.csv`, examine columns, dtypes, missing values.
2. **Clean Data**:
   - Remove 49 rows with `price ≤ 0`.
   - Remove 3 extreme price outliers (`price > $5,000,000`).
   - Cap `sqft_lot` at the 99th percentile (~205,041 sq ft) to prevent numerical instability.
   - Group 14 rare cities (< 15 records) as `"Other"` to prevent coefficient explosion in OHE.
   - Engineer `was_renovated` binary feature.
3. **Train/Test Split**: 80% train / 20% test using `random_state=42`. Split occurs **before** any preprocessing is fitted.
4. **Pipeline**:
   - Numerical branch: `SimpleImputer(median)` → `StandardScaler`
   - Categorical branch: `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`
   - Estimator: `LinearRegression()`
5. **Fit**: Pipeline fitted on training data only.
6. **Evaluate**: Metrics computed on unseen test set.
7. **Save**: Pipeline saved as `models/mlr_pipeline.joblib`. Metrics saved as `models/metrics.json`.

---

## 📈 Model Evaluation Results

> Results computed from the actual trained model — not fabricated.

| Metric          | Training Set | Test Set     |
|-----------------|-------------|--------------|
| R² Score        | 0.687        | **0.660**    |
| MAE             | —            | **$128,103** |
| RMSE            | —            | **$216,849** |
| Samples used    | 3,638        | 910          |

**Interpretation:**
- The model explains ~66% of the variance in house prices on unseen data.
- On average, predictions are off by approximately **$128,000** in either direction.
- The gap between train and test R² is small, indicating no serious overfitting.
- RMSE > MAE suggests occasional larger errors on higher-value properties, which is typical for linear regression on skewed price distributions.

---

## 🗂️ Project Structure

```
house-price-predictor/
├── app.py                  # Main Streamlit application (6 pages)
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── data/
│   └── data.csv            # Raw King County house sales dataset
├── models/
│   ├── mlr_pipeline.joblib # Trained and saved ML pipeline
│   ├── metrics.json        # Saved evaluation metrics
│   └── test_predictions.csv# Actual vs. predicted for performance page
└── src/
    ├── __init__.py
    ├── data_processing.py  # Data loading, cleaning, feature engineering
    ├── train_model.py      # Pipeline building, training, saving
    ├── prediction.py       # Prediction helpers and similar-property finder
    └── visualizations.py   # All Plotly chart functions
```

---

## 🚀 Installation & Running Locally

### Prerequisites
- Python 3.9 or higher
- pip

### Step 1 — Clone or download the project

```bash
# If using Git:
git clone <your-repo-url>
cd house-price-predictor

# Or navigate to the folder manually:
cd "house-price-predictor"
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Run the application

```bash
streamlit run app.py
```

The app will open at **http://localhost:8501** in your browser.

> **First run**: The ML model will be trained automatically and saved to `models/`. Subsequent runs load the saved pipeline instantly.

### Retrain the model manually (optional)

```bash
python src/train_model.py
```

---

## 💡 Example Usage

1. Open the app in your browser.
2. Navigate to **"Predict Property Price"** in the sidebar.
3. Enter a property profile, for example:
   - City: **Seattle**
   - Bedrooms: **3**
   - Bathrooms: **2.0**
   - Living Area: **1,980 sq ft**
   - Lot Size: **7,683 sq ft**
   - Floors: **1.0**
   - Year Built: **1990**
   - Condition: **Good (4)**
   - View: **None (0)**
   - Waterfront: ☐ No
   - Renovated: ☐ No
4. Click **"Estimate Property Price"**.
5. The app will display the estimated value, its position in the market, and similar listings.

---

## ⚠️ Limitations & Future Improvements

### Current Limitations
- **Linear model**: Cannot capture non-linear relationships or interaction effects between features.
- **Data age**: Dataset covers 2014–2015 sales; current King County prices differ substantially.
- **Missing context**: Interior finishes, school districts, walkability, and current interest rates are not in the dataset.
- **Geography**: Only applicable to King County, WA.
- **Rare cities**: Properties in very small towns are grouped as "Other", reducing location granularity.

### Potential Future Improvements
- Use **Ridge or Lasso regression** for better regularisation.
- Try **Gradient Boosting (XGBoost/LightGBM)** for non-linear feature interactions.
- Add **map visualisations** using geographic coordinates.
- Incorporate **ZIP code** as a finer-grained location feature.
- Add **hyperparameter tuning** with cross-validation.
- Expand the dataset with more recent sales data.

---

## 🌐 Deploying Publicly

### Streamlit Community Cloud (Free)
1. Push your project to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect your GitHub repo and set `app.py` as the entry point.
4. Click **Deploy**.

> Make sure `requirements.txt` is correct and `data/data.csv` is included in the repository.

---

## 📜 Disclaimer

EstateIQ is an educational demonstration of applied machine learning. Predictions are model estimates based on 2014–2015 historical data and should **not** be used for financial, investment, or purchasing decisions. For official property valuations, consult a licensed appraiser or real estate professional.
