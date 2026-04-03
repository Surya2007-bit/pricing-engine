"""
train.py — Downloads the Ames Housing dataset, builds a full preprocessing
+ Random Forest pipeline, evaluates it, and saves the artefact as model.joblib.
"""

import pathlib
import warnings
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestRegressor
import joblib

warnings.filterwarnings("ignore")

# ── 1. Load Data ─────────────────────────────────────────────────────────────
print("Loading Ames Housing dataset …")
url = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/"
    "AmesHousing.csv"
)
try:
    df = pd.read_csv(url)
    print(f"  Loaded {len(df):,} rows from URL.")
except Exception:
    # Fallback: use sklearn's fetch_openml
    from sklearn.datasets import fetch_openml
    housing = fetch_openml(name="house_prices", as_frame=True, parser="auto")
    df = housing.frame
    print(f"  Loaded {len(df):,} rows from OpenML.")

# Normalise column names (Ames CSV has a leading space in some versions)
df.columns = df.columns.str.strip()

# Target
TARGET = "SalePrice"
if TARGET not in df.columns:
    # OpenML uses lowercase
    df.columns = [c.replace(" ", "_") for c in df.columns]
    TARGET = "SalePrice"

y = df[TARGET].copy()
X = df.drop(columns=[TARGET, "Order", "PID"], errors="ignore")

# ── 2. Feature typing ────────────────────────────────────────────────────────
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

print(f"  Numeric features : {len(num_cols)}")
print(f"  Categorical features: {len(cat_cols)}")

# ── 3. Preprocessing ─────────────────────────────────────────────────────────
num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_cols),
    ("cat", cat_transformer, cat_cols),
])

# ── 4. Model Pipeline ────────────────────────────────────────────────────────
model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )),
])

# ── 5. Train / Evaluate ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training XGBoost model …")
t0 = time.time()
model_pipeline.fit(X_train, y_train)
elapsed = time.time() - t0
print(f"  Training complete in {elapsed:.1f}s")

preds = model_pipeline.predict(X_test)
mae  = mean_absolute_error(y_test, preds)
r2   = r2_score(y_test, preds)
print(f"\n  Test MAE : ${mae:,.0f}")
print(f"  Test R²  : {r2:.4f}")

# Baseline: predict mean of training set for every test sample
baseline_mae = mean_absolute_error(y_test, np.full(len(y_test), y_train.mean()))
print(f"\n  Baseline MAE (mean predictor): ${baseline_mae:,.0f}")
print(f"  Improvement over baseline    : ${baseline_mae - mae:,.0f} ({(baseline_mae-mae)/baseline_mae*100:.1f}%)")

# ── 6. Save artefact ─────────────────────────────────────────────────────────
out_dir = pathlib.Path(__file__).parent.parent / "app"
out_dir.mkdir(parents=True, exist_ok=True)
artefact_path = out_dir / "model.joblib"

# Store feature column order alongside the pipeline so the API can align inputs
artefact = {
    "pipeline": model_pipeline,
    "feature_columns": X.columns.tolist(),
    "num_cols": num_cols,
    "cat_cols": cat_cols,
    "metrics": {"mae": mae, "r2": r2},
}

joblib.dump(artefact, artefact_path)
print(f"\nModel saved → {artefact_path}")
