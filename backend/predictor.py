"""
predictor.py
------------
Big Mart Sales Prediction Engine
Loads the trained XGBoost model and provides prediction + explanation utilities.
No AI/cloud API dependencies — uses joblib + XGBoost locally.
"""

import os
import logging
from typing import Optional

import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor

from preprocessing import BigMartPreprocessor

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "bigmart_model.pkl")
PREPROCESSOR_PATH = os.path.join(os.path.dirname(__file__), "model", "preprocessor.pkl")


class SalesPredictor:
    """
    Wraps the trained XGBoost model for prediction.
    Provides rule-based feature explanations and business recommendations.
    """

    def __init__(self):
        self.model: Optional[XGBRegressor] = None
        self.preprocessor: Optional[BigMartPreprocessor] = None
        self._load()

    # ──────────────────────────────────────────────────────
    # Load
    # ──────────────────────────────────────────────────────

    def _load(self):
        """Load model and preprocessor from disk."""
        if os.path.exists(MODEL_PATH):
            try:
                self.model = joblib.load(MODEL_PATH)
                logger.info("XGBoost model loaded from %s", MODEL_PATH)
            except Exception as exc:
                logger.error("Failed to load model: %s", exc)

        if os.path.exists(PREPROCESSOR_PATH):
            try:
                self.preprocessor = joblib.load(PREPROCESSOR_PATH)
                logger.info("Preprocessor loaded from %s", PREPROCESSOR_PATH)
            except Exception as exc:
                logger.error("Failed to load preprocessor: %s", exc)

    def is_ready(self) -> bool:
        return self.model is not None and self.preprocessor is not None

    # ──────────────────────────────────────────────────────
    # Prediction
    # ──────────────────────────────────────────────────────

    def predict(self, input_dict: dict) -> dict:
        """
        Predict Item_Outlet_Sales for a single input dict.
        Returns prediction, confidence band, sales tier, and explanation.
        """
        if not self.is_ready():
            raise RuntimeError(
                "Model not ready. Please train the model first via POST /api/train."
            )

        try:
            df = self.preprocessor.preprocess_single(input_dict)
            feature_cols = self._get_feature_columns(df)
            X = df[feature_cols]
            raw_pred = float(self.model.predict(X)[0])
            predicted_sales = max(0.0, round(raw_pred, 2))

            confidence = self._confidence_band(predicted_sales)
            explanation = self._explain(input_dict, predicted_sales)
            recommendations = self.get_recommendations(input_dict, predicted_sales)

            return {
                "predicted_sales": predicted_sales,
                "confidence_lower": confidence["lower"],
                "confidence_upper": confidence["upper"],
                "sales_tier": self._sales_tier(predicted_sales),
                "explanation": explanation,
                "top_factors": self._top_factors(input_dict),
                "recommendations": recommendations,
            }
        except Exception as exc:
            logger.error("Prediction error: %s", exc)
            raise

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run predictions on a full DataFrame."""
        if not self.is_ready():
            raise RuntimeError("Model not ready.")
        processed = self.preprocessor.transform(df.copy())
        feature_cols = self._get_feature_columns(processed)
        X = processed[feature_cols]
        preds = self.model.predict(X)
        df = df.copy()
        df["Predicted_Sales"] = np.maximum(0, preds).round(2)
        return df

    # ──────────────────────────────────────────────────────
    # Feature column alignment
    # ──────────────────────────────────────────────────────

    def _get_feature_columns(self, df: pd.DataFrame) -> list:
        if self.model is not None and hasattr(self.model, "feature_names_in_"):
            return list(self.model.feature_names_in_)
        return list(df.select_dtypes(include=[np.number]).columns)

    # ──────────────────────────────────────────────────────
    # Explanation helpers
    # ──────────────────────────────────────────────────────

    def _explain(self, input_dict: dict, predicted_sales: float) -> str:
        lines = []

        mrp = float(input_dict.get("Item_MRP", 0))
        visibility = float(input_dict.get("Item_Visibility", 0))
        outlet_type = str(input_dict.get("Outlet_Type", ""))
        outlet_size = str(input_dict.get("Outlet_Size", ""))
        location = str(input_dict.get("Outlet_Location_Type", ""))
        est_year = int(input_dict.get("Outlet_Establishment_Year", 2000))
        outlet_age = 2024 - est_year

        # MRP
        if mrp > 200:
            lines.append(f"🟢 **High MRP (₹{mrp:.0f})** — premium-priced items generate higher revenue per unit.")
        elif mrp > 100:
            lines.append(f"🟡 **Moderate MRP (₹{mrp:.0f})** — balanced volume and margin.")
        else:
            lines.append(f"🔴 **Low MRP (₹{mrp:.0f})** — budget items rely on volume to drive sales.")

        # Visibility
        if visibility < 0.04:
            lines.append("🔴 **Very low shelf visibility** — increasing product placement could significantly boost sales.")
        elif visibility < 0.10:
            lines.append("🟡 **Average shelf visibility** — moderate exposure to customers.")
        else:
            lines.append("🟢 **High shelf visibility** — strong product placement drives impulse purchases.")

        # Outlet type
        if "Type3" in outlet_type:
            lines.append("🟢 **Supermarket Type 3** — highest-performing outlet class with largest footfall.")
        elif "Type1" in outlet_type:
            lines.append("🟡 **Supermarket Type 1** — solid performer with consistent sales.")
        elif "Type2" in outlet_type:
            lines.append("🟡 **Supermarket Type 2** — mid-tier performer.")
        elif "Grocery" in outlet_type:
            lines.append("🔴 **Grocery Store** — smaller format; significantly lower average sales volume.")

        # Outlet size
        size_msgs = {
            "High": "🟢 **Large outlet** — higher footfall and more shelf space drives more sales.",
            "Medium": "🟡 **Medium outlet** — average performance.",
            "Small": "🔴 **Small outlet** — limited shelf space and lower footfall.",
        }
        if outlet_size in size_msgs:
            lines.append(size_msgs[outlet_size])

        # Location
        loc_msgs = {
            "Tier 1": "🟢 **Tier 1 city** — high purchasing power boosts sales.",
            "Tier 2": "🟡 **Tier 2 city** — moderate consumer spending.",
            "Tier 3": "🔴 **Tier 3 city** — lower average consumer spending.",
        }
        if location in loc_msgs:
            lines.append(loc_msgs[location])

        # Outlet age
        if outlet_age > 20:
            lines.append(f"🟢 **Established outlet ({outlet_age} yrs)** — loyal customer base supports steady sales.")
        elif outlet_age > 10:
            lines.append(f"🟡 **Mature outlet ({outlet_age} yrs)** — growing customer base.")
        else:
            lines.append(f"🔴 **Newer outlet ({outlet_age} yrs)** — still building customer footfall.")

        # Verdict
        if predicted_sales >= 3500:
            verdict = f"\n\n✅ **Verdict:** Predicted sales of **₹{predicted_sales:,.0f}** are **above average** — strong commercial viability!"
        elif predicted_sales >= 2000:
            verdict = f"\n\n🟡 **Verdict:** Predicted sales of **₹{predicted_sales:,.0f}** are **within average range** — stable performance."
        else:
            verdict = f"\n\n⚠️ **Verdict:** Predicted sales of **₹{predicted_sales:,.0f}** are **below average** — consider pricing or placement optimization."

        return "\n".join(lines) + verdict

    def _top_factors(self, input_dict: dict) -> list[dict]:
        mrp = float(input_dict.get("Item_MRP", 0))
        visibility = float(input_dict.get("Item_Visibility", 0))
        outlet_type = str(input_dict.get("Outlet_Type", ""))
        location = str(input_dict.get("Outlet_Location_Type", ""))
        item_type = str(input_dict.get("Item_Type", "N/A"))

        return [
            {
                "feature": "Item MRP",
                "value": f"₹{mrp:.0f}",
                "impact": "High" if mrp > 150 else "Low",
                "direction": "positive" if mrp > 150 else "negative",
            },
            {
                "feature": "Item Visibility",
                "value": f"{visibility:.3f}",
                "impact": "Medium",
                "direction": "positive" if visibility > 0.07 else "negative",
            },
            {
                "feature": "Outlet Type",
                "value": outlet_type,
                "impact": "High",
                "direction": "positive" if "Supermarket" in outlet_type else "negative",
            },
            {
                "feature": "Location Tier",
                "value": location,
                "impact": "Medium",
                "direction": "positive" if "Tier 1" in location else "negative",
            },
            {
                "feature": "Item Category",
                "value": item_type,
                "impact": "Low",
                "direction": "neutral",
            },
        ]

    @staticmethod
    def _confidence_band(prediction: float, pct: float = 0.12) -> dict:
        margin = prediction * pct
        return {
            "lower": round(max(0, prediction - margin), 2),
            "upper": round(prediction + margin, 2),
        }

    @staticmethod
    def _sales_tier(sales: float) -> str:
        if sales >= 5000:
            return "Excellent"
        elif sales >= 3500:
            return "Good"
        elif sales >= 2000:
            return "Average"
        elif sales >= 1000:
            return "Below Average"
        else:
            return "Poor"

    # ──────────────────────────────────────────────────────
    # Business Recommendations
    # ──────────────────────────────────────────────────────

    def get_recommendations(self, input_dict: dict, predicted_sales: float) -> list[str]:
        recs = []
        mrp = float(input_dict.get("Item_MRP", 0))
        visibility = float(input_dict.get("Item_Visibility", 0))
        outlet_type = str(input_dict.get("Outlet_Type", ""))
        outlet_size = str(input_dict.get("Outlet_Size", ""))

        if predicted_sales < 2000:
            recs.append("📦 **Increase shelf visibility** — move product to eye-level aisles to improve discoverability.")
            if mrp < 100:
                recs.append("💰 **Bundle pricing strategy** — offer combo deals to increase per-transaction value.")
            if "Grocery" in outlet_type:
                recs.append("🏪 **Consider listing in Supermarket Type 1 or Type 3** — significantly higher average sales.")

        if visibility < 0.05:
            recs.append("🔆 **Negotiate better shelf space** — a 2% increase in visibility can lift sales by 8–12%.")

        if outlet_size == "Small":
            recs.append("🏬 **Explore large-format outlets** — High-size outlets average 40% more sales per SKU.")

        if mrp > 250:
            recs.append("🎁 **Introduce loyalty discounts** — premium items benefit from membership price programs.")

        if not recs:
            recs.append("✅ Product is performing well. Maintain current pricing and placement strategy.")
            recs.append("📊 **Review seasonality** — consider seasonal promotions to push sales higher.")

        return recs
