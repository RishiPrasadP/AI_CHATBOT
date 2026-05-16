"""
chatbot.py
----------
Big Mart AI Chatbot - Simple Rule-Based Engine
No LLM, no OpenAI, no Ollama. Pure Python keyword matching + business logic.
Beginner-friendly and fully offline.
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────
# Keyword → Intent mapping
# ──────────────────────────────────────────────────────────

INTENT_KEYWORDS = {
    "predict": [
        "predict", "forecast", "sale", "estimate", "how much", "mrp",
        "item", "outlet", "revenue", "what will",
    ],
    "low_sales": [
        "why low", "sales low", "low sale", "bad sale", "poor sale",
        "not selling", "underperform", "less sale", "decline",
    ],
    "high_sales": [
        "why high", "sales high", "high sale", "good sale", "best sale",
        "top sale", "performing well", "success",
    ],
    "outlet": [
        "outlet", "store", "supermarket", "grocery", "type1", "type2",
        "type3", "which outlet", "best outlet", "compare outlet",
    ],
    "location": [
        "tier 1", "tier 2", "tier 3", "city", "location", "tier one",
        "tier two", "tier three", "which tier", "compare tier",
    ],
    "visibility": [
        "visibility", "shelf", "placement", "display", "shelf space",
        "product placement", "eye level",
    ],
    "mrp": [
        "mrp", "price", "pricing", "retail price", "cost",
        "how much does", "how much should",
    ],
    "item_type": [
        "item type", "product type", "category", "food", "snack",
        "dairy", "frozen", "beverage", "household",
    ],
    "recommend": [
        "recommend", "suggest", "improve", "tip", "strategy", "optimize",
        "what should", "how to increase", "boost", "better",
    ],
    "analyze": [
        "analyze", "analyse", "analysis", "insight", "trend",
        "pattern", "statistic", "stat", "dataset",
    ],
    "upload": [
        "upload", "csv", "file", "dataset", "data file", "load data",
    ],
    "hello": [
        "hi", "hello", "hey", "good morning", "good evening",
        "good afternoon", "start", "help", "what can you",
    ],
    "about": [
        "what are you", "who are you", "about you", "tell me about",
        "what is this", "big mart",
    ],
}

# ──────────────────────────────────────────────────────────
# Response templates
# ──────────────────────────────────────────────────────────

RESPONSES = {
    "hello": (
        "👋 **Hello! I'm Big Mart AI Assistant.**\n\n"
        "I can help you with:\n"
        "- 🔮 **Sales Prediction** — predict Item Outlet Sales using ML\n"
        "- 📊 **Dataset Analysis** — upload a CSV and get insights\n"
        "- 💡 **Business Advice** — tips to improve outlet performance\n"
        "- 🏪 **Outlet Comparison** — compare outlet types and locations\n\n"
        "Try asking: *\"Predict sales\"*, *\"Why are sales low?\"*, or *\"Compare outlets\"*"
    ),

    "about": (
        "🛒 **About Big Mart AI**\n\n"
        "This is a Machine Learning powered Business Intelligence tool for Big Mart retail analytics.\n\n"
        "**Technology Stack:**\n"
        "- 🤖 ML Model: XGBoost Regressor\n"
        "- 🐍 Backend: FastAPI (Python)\n"
        "- 🖥️ Frontend: Streamlit\n"
        "- 📦 Data: Pandas + Scikit-learn\n"
        "- 📊 Charts: Matplotlib + Seaborn\n\n"
        "**What I can do:**\n"
        "Predict sales, analyze datasets, compare outlets, and give business recommendations."
    ),

    "predict": (
        "🔮 **Sales Prediction**\n\n"
        "Use the **Prediction Form** in the sidebar to predict Item Outlet Sales.\n\n"
        "**You'll need to provide:**\n"
        "- 💰 Item MRP (Maximum Retail Price)\n"
        "- 🏷️ Item Type (Snack Foods, Dairy, etc.)\n"
        "- 👁️ Item Visibility (shelf visibility score)\n"
        "- 🏪 Outlet Type (Grocery Store / Supermarket)\n"
        "- 📍 Outlet Location (Tier 1 / 2 / 3 city)\n"
        "- 📅 Outlet Establishment Year\n\n"
        "The XGBoost model will predict the expected sales amount. 📈"
    ),

    "low_sales": (
        "📉 **Why Might Sales Be Low?**\n\n"
        "Sales tend to be lower due to these key factors:\n\n"
        "1. 👁️ **Low Item Visibility** — Product is not placed at eye level or in high-traffic areas\n"
        "2. 🏪 **Grocery Store Outlet** — Grocery stores have 60% lower average sales vs supermarkets\n"
        "3. 💰 **Low Item MRP** — Budget items rely on volume which is harder to achieve\n"
        "4. 📍 **Tier 3 Location** — Lower purchasing power reduces consumer spending\n"
        "5. 🏗️ **Small Outlet Size** — Limited shelf space and lower footfall\n"
        "6. 🆕 **New Outlet** — Newer outlets are still building their customer base\n\n"
        "💡 **Tip:** Use the Prediction Form to test different scenarios!"
    ),

    "high_sales": (
        "📈 **Why Might Sales Be High?**\n\n"
        "These factors drive higher sales performance:\n\n"
        "1. 👁️ **High Item Visibility** — Prime shelf placement increases impulse purchases\n"
        "2. 🏪 **Supermarket Type 3** — Highest footfall and largest format\n"
        "3. 💰 **High Item MRP** — Premium products generate higher revenue per unit\n"
        "4. 📍 **Tier 1 Location** — Urban centers with higher purchasing power\n"
        "5. 🏬 **Large Outlet Size** — More shelf space = more products = more sales\n"
        "6. ⭐ **Established Outlet** — 20+ year outlets have loyal customer bases\n\n"
        "**Best combination:** High MRP item + Supermarket Type 3 + Tier 1 city ✅"
    ),

    "outlet": (
        "🏪 **Outlet Type Comparison**\n\n"
        "| Outlet Type | Avg Sales | Footfall | Best For |\n"
        "|---|---|---|---|\n"
        "| Supermarket Type 3 | ₹3,694 | Very High | Premium & bulk items |\n"
        "| Supermarket Type 1 | ₹2,316 | High | General merchandise |\n"
        "| Supermarket Type 2 | ₹1,996 | Medium | Mid-range products |\n"
        "| Grocery Store | ₹340 | Low | Essential groceries |\n\n"
        "**Key Insight:** Supermarket Type 3 outlets generate **10x more** revenue than grocery stores.\n\n"
        "📊 Visit the **Dashboard** tab to see live outlet comparison charts!"
    ),

    "location": (
        "📍 **Location Tier Analysis**\n\n"
        "Big Mart operates across 3 city tiers:\n\n"
        "| Location | Avg Sales | Consumer Spending | Competition |\n"
        "|---|---|---|---|\n"
        "| Tier 1 (Metro) | ₹2,500+ | High | High |\n"
        "| Tier 2 (City) | ₹2,100 | Moderate | Moderate |\n"
        "| Tier 3 (Town) | ₹1,900 | Lower | Low |\n\n"
        "**Key Insight:** Tier 1 cities have higher purchasing power but also higher competition.\n"
        "Tier 3 towns may offer lower sales but also lower operating costs.\n\n"
        "Strategy depends on your product category and margin requirements."
    ),

    "visibility": (
        "👁️ **Item Visibility Impact**\n\n"
        "Shelf visibility is one of the **most impactful factors** on sales:\n\n"
        "- 🔴 **Very Low (< 0.04)** — Product is hard to find, impulse buys near zero\n"
        "- 🟡 **Average (0.04 – 0.10)** — Moderate exposure, standard sales\n"
        "- 🟢 **High (> 0.10)** — Prime placement, maximum impulse purchases\n\n"
        "**Research shows:** A **2% increase in visibility** can boost sales by **8–12%**\n\n"
        "💡 **Tips to improve visibility:**\n"
        "- Place products at eye level (1.2m–1.6m height)\n"
        "- Use end-of-aisle displays\n"
        "- Negotiate better shelf space with category managers\n"
        "- Use bright packaging or promotional tags"
    ),

    "mrp": (
        "💰 **Item MRP & Pricing Strategy**\n\n"
        "MRP is the **strongest single predictor** of sales in the Big Mart model:\n\n"
        "| MRP Range | Category | Strategy |\n"
        "|---|---|---|\n"
        "| ₹0 – ₹80 | Budget | Volume-based, bundle deals |\n"
        "| ₹80 – ₹180 | Mid-range | Balanced margin + volume |\n"
        "| ₹180 – ₹300 | Premium | Loyalty programs, premium placement |\n"
        "| ₹300+ | Luxury | Exclusive placement, targeted marketing |\n\n"
        "**Insight:** Higher MRP generally correlates with higher predicted sales in Big Mart data."
    ),

    "item_type": (
        "🏷️ **Product Category Performance**\n\n"
        "Average sales by item category (Big Mart benchmark):\n\n"
        "| Category | Avg Sales | Trend |\n"
        "|---|---|---|\n"
        "| Seafood | ₹2,687 | 📈 High |\n"
        "| Starchy Foods | ₹2,480 | 📈 High |\n"
        "| Household | ₹2,126 | 📊 Medium |\n"
        "| Dairy | ₹2,010 | 📊 Medium |\n"
        "| Baking Goods | ₹1,956 | 📊 Medium |\n"
        "| Breads | ₹1,891 | 📉 Below Avg |\n\n"
        "📊 Upload your own dataset to see your product performance!"
    ),

    "recommend": (
        "💼 **Sales Improvement Recommendations**\n\n"
        "Here are proven strategies to boost Big Mart sales:\n\n"
        "1. 🏪 **Upgrade Outlet Type** — List products in Supermarket Type 3 for max revenue\n"
        "2. 👁️ **Increase Visibility** — Negotiate eye-level shelf space (biggest ROI)\n"
        "3. 💰 **Premium Pricing** — Health and Low Fat items support higher MRP\n"
        "4. 📍 **Target Tier 1 Cities** — Higher spending power for premium products\n"
        "5. 📦 **Bundle Deals** — Combine low-MRP items to increase basket size\n"
        "6. 🎁 **Loyalty Programs** — For items MRP > ₹250, offer loyalty discounts\n"
        "7. 📅 **Seasonal Promotions** — Boost visibility during festive seasons\n"
        "8. 🏬 **Large Format Stores** — 40% more sales per SKU in High-size outlets\n\n"
        "Run a prediction to get personalized recommendations! 🔮"
    ),

    "analyze": (
        "📊 **Dataset Analysis**\n\n"
        "Upload your CSV dataset to get detailed insights:\n\n"
        "**What you'll get:**\n"
        "- 📋 Data overview (rows, columns, data types)\n"
        "- ❓ Missing value report\n"
        "- 📈 Sales distribution chart\n"
        "- 🏪 Outlet type performance comparison\n"
        "- 🔥 Correlation heatmap\n"
        "- 📊 Item category analysis\n\n"
        "Go to the **Dataset Analysis** tab and upload your CSV file to begin! 📁"
    ),

    "upload": (
        "📁 **Upload Dataset**\n\n"
        "You can upload your Big Mart CSV dataset for analysis.\n\n"
        "**Steps:**\n"
        "1. Go to **Dataset Analysis** in the navigation\n"
        "2. Use the **file uploader** in the sidebar\n"
        "3. Upload your `.csv` file\n"
        "4. Explore charts and statistics automatically!\n\n"
        "**Supported format:** Big Mart Sales train/test CSV\n"
        "**Required columns:** Item_Identifier, Item_MRP, Outlet_Type, etc."
    ),

    "default": (
        "🤔 **I'm not sure I understood that.**\n\n"
        "Here are things I can help with:\n\n"
        "- 🔮 Type **\"predict sales\"** to open the prediction form\n"
        "- 📉 Type **\"why are sales low\"** for sales analysis\n"
        "- 🏪 Type **\"compare outlets\"** for outlet comparison\n"
        "- 💡 Type **\"recommend strategies\"** for business tips\n"
        "- 📊 Type **\"analyze dataset\"** for data insights\n"
        "- 📍 Type **\"tier comparison\"** for location analysis\n\n"
        "Or use the navigation tabs to explore the dashboard! 😊"
    ),
}


# ──────────────────────────────────────────────────────────
# Core chatbot engine
# ──────────────────────────────────────────────────────────

class BigMartChatbot:
    """
    Simple rule-based chatbot for Big Mart sales intelligence.
    Uses keyword matching — no LLM, no API keys, fully offline.
    """

    def __init__(self):
        self.conversation_history: list[dict] = []

    def detect_intent(self, message: str) -> str:
        """Detect user intent based on keyword matching."""
        msg = message.lower().strip()

        # Score each intent
        scores: dict[str, int] = {}
        for intent, keywords in INTENT_KEYWORDS.items():
            scores[intent] = sum(
                1 for kw in keywords if kw in msg
            )

        best_intent = max(scores, key=scores.get)
        if scores[best_intent] == 0:
            return "default"
        return best_intent

    def get_response(self, user_message: str) -> dict:
        """
        Process user message and return a response dict.

        Returns:
            {
                "response": str,
                "intent": str,
                "suggestions": list[str],
            }
        """
        intent = self.detect_intent(user_message)
        response_text = RESPONSES.get(intent, RESPONSES["default"])

        # Store in history
        self.conversation_history.append({
            "role": "user",
            "content": user_message,
        })
        self.conversation_history.append({
            "role": "assistant",
            "content": response_text,
            "intent": intent,
        })

        # Follow-up suggestions based on intent
        suggestions = self._get_suggestions(intent)

        return {
            "response": response_text,
            "intent": intent,
            "suggestions": suggestions,
        }

    def get_history(self) -> list[dict]:
        """Return the conversation history."""
        return self.conversation_history

    def clear_history(self):
        """Clear the conversation history."""
        self.conversation_history = []

    @staticmethod
    def _get_suggestions(intent: str) -> list[str]:
        """Return context-aware follow-up suggestions."""
        suggestion_map = {
            "hello":      ["Predict sales", "Compare outlets", "Show me recommendations"],
            "predict":    ["Why are sales low?", "How to improve sales?", "Compare outlet types"],
            "low_sales":  ["How to improve visibility?", "Best outlet type?", "Recommend strategies"],
            "high_sales": ["Predict my product", "Which location is best?", "Pricing tips"],
            "outlet":     ["Compare locations", "How to improve sales?", "Best item type?"],
            "location":   ["Compare outlet types", "How to increase sales?", "Best pricing strategy"],
            "visibility": ["How to increase MRP?", "Best outlet type?", "Compare tiers"],
            "mrp":        ["Item visibility tips", "Outlet comparison", "Recommend strategies"],
            "recommend":  ["Predict sales now", "Analyze my dataset", "Compare outlets"],
            "analyze":    ["Upload dataset", "Predict sales", "Show recommendations"],
            "upload":     ["Analyze dataset", "Predict sales", "Compare outlets"],
            "default":    ["Predict sales", "Why are sales low?", "Compare outlets"],
        }
        return suggestion_map.get(intent, ["Predict sales", "Compare outlets", "Get recommendations"])


# ──────────────────────────────────────────────────────────
# Singleton instance (used by FastAPI)
# ──────────────────────────────────────────────────────────

_chatbot_instance: Optional[BigMartChatbot] = None


def get_chatbot() -> BigMartChatbot:
    """Return the global chatbot singleton."""
    global _chatbot_instance
    if _chatbot_instance is None:
        _chatbot_instance = BigMartChatbot()
    return _chatbot_instance
