"""
train_model.py
--------------
Big Mart Sales – Model Training Script
Run this once to train and save the XGBoost model + preprocessor.

Usage:
    python train_model.py                      # synthetic data
    python train_model.py --data ../data/train.csv  # real data
"""

import argparse
import os
import logging
import warnings

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from xgboost import XGBRegressor

from preprocessing import BigMartPreprocessor

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "bigmart_model.pkl")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────
# Synthetic data generator
# ──────────────────────────────────────────────────────────

def generate_synthetic_data(n: int = 8523) -> pd.DataFrame:
    """Generate realistic synthetic Big Mart training data."""
    logger.info("Generating synthetic training data (%d rows) ...", n)
    np.random.seed(42)

    item_types = [
        "Snack Foods", "Dairy", "Canned", "Fruits and Vegetables", "Frozen Foods",
        "Baking Goods", "Meat", "Soft Drinks", "Household", "Breads",
        "Health and Hygiene", "Hard Drinks", "Starchy Foods", "Breakfast",
        "Seafood", "Others",
    ]
    outlet_types = ["Supermarket Type1", "Supermarket Type2", "Supermarket Type3", "Grocery Store"]
    outlet_sizes = ["High", "Medium", "Small"]
    outlet_locs = ["Tier 1", "Tier 2", "Tier 3"]
    fat_contents = ["Low Fat", "Regular"]
    outlets = [f"OUT{str(i).zfill(3)}" for i in range(10, 55, 5)]
    items = [f"FD{np.random.choice(['A', 'B', 'C', 'D'])}{str(i).zfill(2)}" for i in range(100)]

    otype = np.random.choice(outlet_types, n, p=[0.5, 0.2, 0.2, 0.1])
    oloc = np.random.choice(outlet_locs, n, p=[0.3, 0.35, 0.35])
    osize = np.random.choice(outlet_sizes, n, p=[0.25, 0.45, 0.30])
    est_year = np.random.choice(range(1985, 2010), n)
    mrp = np.random.uniform(30, 300, n)
    visibility = np.random.uniform(0.01, 0.25, n)
    weight = np.random.uniform(4, 22, n)

    outlet_bonus = np.where(otype == "Supermarket Type3", 1.6,
                   np.where(otype == "Supermarket Type2", 1.3,
                   np.where(otype == "Supermarket Type1", 1.1, 0.6)))
    loc_bonus = np.where(oloc == "Tier 1", 1.15, np.where(oloc == "Tier 2", 1.0, 0.90))
    size_bonus = np.where(osize == "High", 1.2, np.where(osize == "Medium", 1.0, 0.85))
    vis_bonus = 1 + visibility * 3

    sales = (mrp * 12 * outlet_bonus * loc_bonus * size_bonus * vis_bonus
             + np.random.normal(0, 300, n))
    sales = np.maximum(100, sales)

    return pd.DataFrame({
        "Item_Identifier": np.random.choice(items, n),
        "Item_Weight": weight,
        "Item_Fat_Content": np.random.choice(fat_contents, n, p=[0.65, 0.35]),
        "Item_Visibility": visibility,
        "Item_Type": np.random.choice(item_types, n),
        "Item_MRP": mrp.round(2),
        "Outlet_Identifier": np.random.choice(outlets, n),
        "Outlet_Establishment_Year": est_year,
        "Outlet_Size": osize,
        "Outlet_Location_Type": oloc,
        "Outlet_Type": otype,
        "Item_Outlet_Sales": sales.round(2),
    })


# ──────────────────────────────────────────────────────────
# Training pipeline
# ──────────────────────────────────────────────────────────

def train(data_path: str | None = None) -> dict:
    """
    Full training pipeline:
    1. Load / generate data
    2. Preprocess
    3. Train XGBoost
    4. Evaluate
    5. Save model + preprocessor

    Returns metrics dict.
    """
    # 1. Load data
    if data_path and os.path.exists(data_path):
        logger.info("Loading data from %s", data_path)
        df = pd.read_csv(data_path)
    else:
        logger.warning("No data file provided / found. Using synthetic data.")
        df = generate_synthetic_data()

    logger.info("Dataset shape: %s", df.shape)

    # 2. Separate target
    if "Item_Outlet_Sales" not in df.columns:
        raise ValueError("Target column 'Item_Outlet_Sales' not found in dataset.")

    target = df["Item_Outlet_Sales"].copy()
    df_features = df.drop(columns=["Item_Outlet_Sales"])

    # 3. Preprocess
    preprocessor = BigMartPreprocessor()
    df_processed = preprocessor.fit_transform(df_features)

    X = df_processed.select_dtypes(include=[np.number])
    y = target.values

    logger.info("Feature matrix: %s", X.shape)

    # 4. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 5. Train XGBoost
    logger.info("Training XGBoost Regressor ...")
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # 6. Evaluate
    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "r2_score": round(r2, 4),
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
    }

    logger.info("RMSE : %.2f | MAE : %.2f | R2 : %.4f", rmse, mae, r2)

    # 7. Save artefacts
    joblib.dump(model, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    logger.info("Model saved to %s", MODEL_PATH)
    logger.info("Preprocessor saved to %s", PREPROCESSOR_PATH)

    return metrics


# ──────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Big Mart XGBoost model")
    parser.add_argument("--data", type=str, default=None, help="Path to training CSV file")
    args = parser.parse_args()

    metrics = train(data_path=args.data)
    print("\nTraining complete!")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
