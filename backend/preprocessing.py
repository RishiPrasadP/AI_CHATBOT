"""
preprocessing.py
----------------
Big Mart Sales Prediction - Data Preprocessing Module
Handles all data cleaning, missing value imputation, and feature encoding.
No external AI dependencies - uses scikit-learn only.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import logging

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────

CATEGORICAL_COLUMNS = [
    "Item_Identifier",
    "Item_Fat_Content",
    "Item_Type",
    "Outlet_Identifier",
    "Outlet_Size",
    "Outlet_Location_Type",
    "Outlet_Type",
]

NUMERICAL_COLUMNS = [
    "Item_Weight",
    "Item_Visibility",
    "Item_MRP",
    "Outlet_Establishment_Year",
]

ALL_FEATURES = [
    "Item_Weight",
    "Item_Fat_Content",
    "Item_Visibility",
    "Item_Type",
    "Item_MRP",
    "Outlet_Identifier",
    "Outlet_Establishment_Year",
    "Outlet_Size",
    "Outlet_Location_Type",
    "Outlet_Type",
]

FAT_CONTENT_MAP = {
    "LF": "Low Fat",
    "low fat": "Low Fat",
    "reg": "Regular",
}

ITEM_TYPE_CATEGORIES = [
    "Baking Goods", "Breads", "Breakfast", "Canned", "Dairy",
    "Frozen Foods", "Fruits and Vegetables", "Hard Drinks",
    "Health and Hygiene", "Household", "Meat", "Others", "Seafood",
    "Snack Foods", "Soft Drinks", "Starchy Foods",
]

OUTLET_TYPES = [
    "Grocery Store",
    "Supermarket Type1",
    "Supermarket Type2",
    "Supermarket Type3",
]

OUTLET_SIZES = ["High", "Medium", "Small"]
OUTLET_LOCATIONS = ["Tier 1", "Tier 2", "Tier 3"]


# ──────────────────────────────────────────────────────────
# Preprocessing class
# ──────────────────────────────────────────────────────────

class BigMartPreprocessor:
    """End-to-end preprocessing pipeline for Big Mart Sales data."""

    def __init__(self):
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.item_avg_weight: dict = {}
        self.outlet_avg_visibility: dict = {}

    # ----------------------------------------------------------
    # Public API
    # ----------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data and return transformed DataFrame."""
        df = df.copy()
        df = self._clean_fat_content(df)
        df = self._impute_item_weight_fit(df)
        df = self._impute_item_visibility_fit(df)
        df = self._add_outlet_age(df)
        df = self._encode_categoricals_fit(df)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using already-fitted encoders."""
        df = df.copy()
        df = self._clean_fat_content(df)
        df = self._impute_item_weight_transform(df)
        df = self._impute_item_visibility_transform(df)
        df = self._add_outlet_age(df)
        df = self._encode_categoricals_transform(df)
        return df

    def preprocess_single(self, input_dict: dict) -> pd.DataFrame:
        """
        Preprocess a single prediction row from a user-provided dict.
        Returns a DataFrame ready for model inference.
        """
        df = pd.DataFrame([input_dict])
        df = self._clean_fat_content(df)
        df = self._impute_item_weight_transform(df)
        df = self._impute_item_visibility_transform(df)
        df = self._add_outlet_age(df)
        df = self._encode_categoricals_transform(df)
        return df

    # ----------------------------------------------------------
    # Fat Content
    # ----------------------------------------------------------

    @staticmethod
    def _clean_fat_content(df: pd.DataFrame) -> pd.DataFrame:
        if "Item_Fat_Content" in df.columns:
            df["Item_Fat_Content"] = df["Item_Fat_Content"].replace(FAT_CONTENT_MAP)
        return df

    # ----------------------------------------------------------
    # Missing Values
    # ----------------------------------------------------------

    def _impute_item_weight_fit(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Item_Weight" in df.columns and "Item_Identifier" in df.columns:
            self.item_avg_weight = (
                df.groupby("Item_Identifier")["Item_Weight"].mean().to_dict()
            )
            df["Item_Weight"] = df.apply(
                lambda row: self.item_avg_weight.get(
                    row["Item_Identifier"], df["Item_Weight"].mean()
                ) if pd.isna(row["Item_Weight"]) else row["Item_Weight"],
                axis=1,
            )
        return df

    def _impute_item_weight_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Item_Weight" in df.columns and "Item_Identifier" in df.columns:
            global_mean = (
                np.mean(list(self.item_avg_weight.values()))
                if self.item_avg_weight else 12.0
            )
            df["Item_Weight"] = df.apply(
                lambda row: self.item_avg_weight.get(row["Item_Identifier"], global_mean)
                if pd.isna(row["Item_Weight"]) else row["Item_Weight"],
                axis=1,
            )
        elif "Item_Weight" in df.columns:
            df["Item_Weight"] = df["Item_Weight"].fillna(12.0)
        return df

    def _impute_item_visibility_fit(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Item_Visibility" in df.columns:
            df["Item_Visibility"] = df["Item_Visibility"].replace(0, np.nan)
            if "Outlet_Identifier" in df.columns:
                self.outlet_avg_visibility = (
                    df.groupby("Outlet_Identifier")["Item_Visibility"].mean().to_dict()
                )
                df["Item_Visibility"] = df.apply(
                    lambda row: self.outlet_avg_visibility.get(
                        row["Outlet_Identifier"], 0.06
                    ) if pd.isna(row["Item_Visibility"]) else row["Item_Visibility"],
                    axis=1,
                )
            else:
                df["Item_Visibility"] = df["Item_Visibility"].fillna(0.06)
        return df

    def _impute_item_visibility_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Item_Visibility" in df.columns:
            df["Item_Visibility"] = df["Item_Visibility"].replace(0, np.nan)
            if "Outlet_Identifier" in df.columns:
                df["Item_Visibility"] = df.apply(
                    lambda row: self.outlet_avg_visibility.get(
                        row["Outlet_Identifier"], 0.06
                    ) if pd.isna(row["Item_Visibility"]) else row["Item_Visibility"],
                    axis=1,
                )
            else:
                df["Item_Visibility"] = df["Item_Visibility"].fillna(0.06)
        return df

    # ----------------------------------------------------------
    # Feature Engineering
    # ----------------------------------------------------------

    @staticmethod
    def _add_outlet_age(df: pd.DataFrame) -> pd.DataFrame:
        if "Outlet_Establishment_Year" in df.columns:
            df["Outlet_Age"] = 2024 - df["Outlet_Establishment_Year"]
            df.drop(columns=["Outlet_Establishment_Year"], inplace=True, errors="ignore")
        return df

    # ----------------------------------------------------------
    # Encoding
    # ----------------------------------------------------------

    def _encode_categoricals_fit(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
        for col in cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        return df

    def _encode_categoricals_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
        for col in cols:
            if col in self.label_encoders:
                le = self.label_encoders[col]
                df[col] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0]
                    if x in le.classes_ else len(le.classes_)
                )
            else:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        return df


# ──────────────────────────────────────────────────────────
# Standalone helpers
# ──────────────────────────────────────────────────────────

def get_default_input() -> dict:
    """Return a sample prediction input with sensible defaults."""
    return {
        "Item_Identifier": "FDP10",
        "Item_Weight": 12.0,
        "Item_Fat_Content": "Low Fat",
        "Item_Visibility": 0.07,
        "Item_Type": "Snack Foods",
        "Item_MRP": 150.0,
        "Outlet_Identifier": "OUT049",
        "Outlet_Establishment_Year": 1999,
        "Outlet_Size": "Medium",
        "Outlet_Location_Type": "Tier 1",
        "Outlet_Type": "Supermarket Type1",
    }


def analyze_dataframe(df: pd.DataFrame) -> dict:
    """Return a rich summary of the uploaded DataFrame for analytics."""
    summary = {}
    try:
        summary["shape"] = list(df.shape)
        summary["columns"] = list(df.columns)
        summary["dtypes"] = df.dtypes.astype(str).to_dict()
        summary["missing_values"] = df.isnull().sum().to_dict()
        summary["missing_pct"] = (df.isnull().mean() * 100).round(2).to_dict()

        numeric_df = df.select_dtypes(include=[np.number])
        if not numeric_df.empty:
            summary["numeric_stats"] = numeric_df.describe().round(2).to_dict()

        if "Item_Outlet_Sales" in df.columns:
            sales = df["Item_Outlet_Sales"]
            summary["sales_stats"] = {
                "mean": round(float(sales.mean()), 2),
                "median": round(float(sales.median()), 2),
                "std": round(float(sales.std()), 2),
                "min": round(float(sales.min()), 2),
                "max": round(float(sales.max()), 2),
            }
            if "Outlet_Type" in df.columns:
                summary["sales_by_outlet_type"] = (
                    df.groupby("Outlet_Type")["Item_Outlet_Sales"]
                    .mean().round(2).to_dict()
                )
            if "Item_Type" in df.columns:
                summary["sales_by_item_type"] = (
                    df.groupby("Item_Type")["Item_Outlet_Sales"]
                    .mean().round(2).sort_values(ascending=False).to_dict()
                )
            if "Outlet_Location_Type" in df.columns:
                summary["sales_by_location"] = (
                    df.groupby("Outlet_Location_Type")["Item_Outlet_Sales"]
                    .mean().round(2).to_dict()
                )
    except Exception as exc:
        logger.error("Error analyzing dataframe: %s", exc)
        summary["error"] = str(exc)
    return summary
