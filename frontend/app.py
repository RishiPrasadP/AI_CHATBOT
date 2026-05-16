"""
app.py - Big Mart AI Sales Chatbot (Streamlit Frontend)
Simple, clean, fully local - no LLM/API keys required.
"""

import os
import io
import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Big Mart AI Chatbot",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); color: #f0f0f0; }
.main-header {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    padding: 1.2rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
    text-align: center; box-shadow: 0 8px 32px rgba(102,126,234,0.4);
}
.main-header h1 { color: white; font-size: 1.8rem; font-weight: 700; margin: 0; }
.main-header p  { color: rgba(255,255,255,0.85); margin: 0.2rem 0 0; font-size: 0.95rem; }
.chat-user {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white; padding: 0.75rem 1rem; border-radius: 18px 18px 4px 18px;
    margin: 0.4rem 0; max-width: 78%; margin-left: auto;
    box-shadow: 0 4px 15px rgba(102,126,234,0.35);
}
.chat-bot {
    background: rgba(255,255,255,0.08); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.15); color: #f0f0f0;
    padding: 0.75rem 1rem; border-radius: 18px 18px 18px 4px;
    margin: 0.4rem 0; max-width: 85%;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}
.metric-card {
    background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 12px; padding: 1rem; text-align: center;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-value { font-size: 1.7rem; font-weight: 700; color: #a78bfa; }
.metric-label { font-size: 0.78rem; color: rgba(255,255,255,0.6); margin-top: 0.2rem; }
.pred-box {
    background: linear-gradient(135deg, rgba(102,126,234,0.2), rgba(118,75,162,0.2));
    border: 1px solid rgba(102,126,234,0.5); border-radius: 14px; padding: 1.2rem; margin: 0.6rem 0;
}
.pred-value { font-size: 2.2rem; font-weight: 700; color: #a78bfa; text-align: center; }
.tier-badge { display: inline-block; padding: 0.2rem 0.7rem; border-radius: 20px; font-size: 0.78rem; font-weight: 600; }
.tier-Excellent { background: #065f46; color: #6ee7b7; }
.tier-Good      { background: #1e3a5f; color: #93c5fd; }
.tier-Average   { background: #78350f; color: #fcd34d; }
.tier-Below     { background: #7f1d1d; color: #fca5a5; }
.tier-Poor      { background: #374151; color: #d1d5db; }
.stButton>button {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important; border: none !important; border-radius: 8px !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] { background: rgba(15,12,41,0.97) !important; }
.stTextInput>div>div>input, .stSelectbox>div>div, .stNumberInput>div>div>input {
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    color: #f0f0f0 !important; border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)


# ── API helpers ───────────────────────────────────────────

def api(method, path, **kwargs):
    try:
        r = requests.request(method, f"{BACKEND_URL}{path}", timeout=30, **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to backend. Is FastAPI running on port 8000?")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None

def send_chat(message):
    return api("POST", "/api/chat", json={"message": message})

def run_prediction(payload):
    return api("POST", "/api/predict", json=payload)

def get_analytics():
    return api("GET", "/api/analytics")


# ── Session state ─────────────────────────────────────────

def init_state():
    defaults = {
        "messages": [],
        "last_prediction": None,
        "last_pred_input": None,
        "uploaded_df": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── Sidebar ───────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🛒 Big Mart AI")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["💬 Chat", "🔮 Predict", "📊 Dashboard", "📈 Dataset Analysis"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### 📁 Upload Dataset")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        df_up = pd.read_csv(uploaded_file)
        st.session_state.uploaded_df = df_up
        st.success(f"✅ Loaded {len(df_up):,} rows × {len(df_up.columns)} cols")

    st.markdown("---")
    st.markdown(
        "<small style='color:rgba(255,255,255,0.4);'>"
        "Powered by XGBoost + FastAPI + Streamlit<br>No API keys required</small>",
        unsafe_allow_html=True,
    )


# ── Header ────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
  <h1>🛒 Big Mart AI Sales Intelligence</h1>
  <p>Conversational ML · Sales Prediction · Business Analytics</p>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════
# PAGE: CHAT
# ═════════════════════════════════════════════════════════
if "Chat" in page:

    # Quick prompt chips
    st.markdown("**Quick questions:**")
    cols = st.columns(4)
    quick = [
        ("🔮 Predict", "How do I predict sales?"),
        ("📉 Low Sales", "Why are sales low?"),
        ("🏪 Outlets", "Compare outlet types"),
        ("💡 Tips", "Recommend strategies to improve sales"),
    ]
    for col, (label, prompt) in zip(cols, quick):
        with col:
            if st.button(label, use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": prompt})
                resp = send_chat(prompt)
                if resp:
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": resp["response"],
                        "suggestions": resp.get("suggestions", []),
                    })
                st.rerun()

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # Chat history
    chat_box = st.container()
    with chat_box:
        if not st.session_state.messages:
            st.markdown("""
            <div style="text-align:center;padding:2.5rem;color:rgba(255,255,255,0.4);">
                <div style="font-size:3.5rem">🤖</div>
                <p>Ask me anything about Big Mart sales!<br>
                <small>Try: "Why are sales low?" or "Compare outlets"</small></p>
            </div>""", unsafe_allow_html=True)

        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-user">👤 {msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="chat-bot">🤖 {msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
                sugg = msg.get("suggestions", [])
                if sugg:
                    s_cols = st.columns(len(sugg))
                    for sc, s in zip(s_cols, sugg):
                        with sc:
                            if st.button(s, key=f"sugg_{s}_{id(msg)}", use_container_width=True):
                                st.session_state.messages.append({"role": "user", "content": s})
                                resp2 = send_chat(s)
                                if resp2:
                                    st.session_state.messages.append({
                                        "role": "assistant",
                                        "content": resp2["response"],
                                        "suggestions": resp2.get("suggestions", []),
                                    })
                                st.rerun()

    # Input form
    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    with st.form("chat_form", clear_on_submit=True):
        c1, c2 = st.columns([8, 1])
        user_input = c1.text_input(
            "Message", placeholder="Ask about sales, outlets, predictions…",
            label_visibility="collapsed",
        )
        send = c2.form_submit_button("Send")

    if send and user_input.strip():
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.spinner("Thinking…"):
            resp = send_chat(user_input)
        if resp:
            st.session_state.messages.append({
                "role": "assistant",
                "content": resp["response"],
                "suggestions": resp.get("suggestions", []),
            })
        st.rerun()

    if st.session_state.messages:
        if st.button("🗑 Clear Chat", use_container_width=False):
            st.session_state.messages = []
            api("DELETE", "/api/chat/history")
            st.rerun()


# ═════════════════════════════════════════════════════════
# PAGE: PREDICT
# ═════════════════════════════════════════════════════════
elif "Predict" in page:
    st.markdown("## 🔮 Sales Prediction")
    st.markdown("Fill in the product and outlet details below to get a prediction from the XGBoost model.")

    with st.form("predict_form"):
        st.markdown("### 🏷️ Item Details")
        c1, c2, c3 = st.columns(3)
        item_mrp = c1.number_input("Item MRP (₹)", 30.0, 500.0, 150.0, step=5.0)
        item_type = c2.selectbox("Item Type", [
            "Snack Foods", "Dairy", "Canned", "Fruits and Vegetables", "Frozen Foods",
            "Baking Goods", "Meat", "Soft Drinks", "Household", "Breads",
            "Health and Hygiene", "Hard Drinks", "Starchy Foods", "Breakfast", "Seafood", "Others",
        ])
        fat_content = c3.selectbox("Fat Content", ["Low Fat", "Regular"])

        c4, c5 = st.columns(2)
        item_visibility = c4.slider("Item Visibility", 0.001, 0.30, 0.07, step=0.001)
        item_weight = c5.number_input("Item Weight (kg)", 1.0, 25.0, 12.0)

        st.markdown("### 🏪 Outlet Details")
        c6, c7, c8 = st.columns(3)
        outlet_type = c6.selectbox("Outlet Type", [
            "Supermarket Type1", "Supermarket Type2", "Supermarket Type3", "Grocery Store",
        ])
        outlet_size = c7.selectbox("Outlet Size", ["High", "Medium", "Small"])
        outlet_loc = c8.selectbox("Outlet Location", ["Tier 1", "Tier 2", "Tier 3"])
        outlet_year = st.number_input("Establishment Year", 1985, 2020, 1999)

        submitted = st.form_submit_button("🚀 Predict Sales", use_container_width=True)

    if submitted:
        payload = {
            "Item_Identifier": "FDP10",
            "Item_Weight": float(item_weight),
            "Item_Fat_Content": fat_content,
            "Item_Visibility": float(item_visibility),
            "Item_Type": item_type,
            "Item_MRP": float(item_mrp),
            "Outlet_Identifier": "OUT049",
            "Outlet_Establishment_Year": int(outlet_year),
            "Outlet_Size": outlet_size,
            "Outlet_Location_Type": outlet_loc,
            "Outlet_Type": outlet_type,
        }
        with st.spinner("Running XGBoost prediction…"):
            result = run_prediction(payload)

        if result and "result" in result:
            pred = result["result"]
            st.session_state.last_prediction = pred
            st.session_state.last_pred_input = payload

            sales = pred["predicted_sales"]
            tier = pred["sales_tier"]

            st.markdown(f"""
            <div class="pred-box">
                <p style="text-align:center;color:rgba(255,255,255,0.7);margin:0 0 0.3rem">
                    Predicted Item Outlet Sales
                </p>
                <div class="pred-value">₹{sales:,.2f}</div>
                <div style="text-align:center;margin-top:0.5rem">
                    <span class="tier-badge tier-{tier.split()[0]}">{tier}</span>
                    &nbsp;
                    <span style="color:rgba(255,255,255,0.5);font-size:0.8rem">
                        ₹{pred['confidence_lower']:,.0f} – ₹{pred['confidence_upper']:,.0f} range
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### 📋 Key Factors")
                st.markdown(pred["explanation"])
            with col_b:
                st.markdown("#### 💼 Recommendations")
                for rec in pred.get("recommendations", []):
                    st.markdown(f"- {rec}")

            # Top factors chart
            st.markdown("#### 📊 Factor Impact")
            factors = pred.get("top_factors", [])
            if factors:
                colors = ["#22c55e" if f["direction"] == "positive" else
                          "#ef4444" if f["direction"] == "negative" else
                          "#a78bfa" for f in factors]
                fig, ax = plt.subplots(figsize=(8, 3))
                fig.patch.set_alpha(0)
                ax.set_facecolor("none")
                feat_labels = [f["feature"] for f in factors]
                impacts = [3 if f["impact"] == "High" else 2 if f["impact"] == "Medium" else 1 for f in factors]
                ax.barh(feat_labels, impacts, color=colors)
                ax.set_xlabel("Relative Impact", color="white")
                ax.tick_params(colors="white")
                for spine in ax.spines.values():
                    spine.set_edgecolor("rgba(255,255,255,0.2)")
                st.pyplot(fig)
                plt.close(fig)


# ═════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═════════════════════════════════════════════════════════
elif "Dashboard" in page:
    st.markdown("## 📊 Sales Analytics Dashboard")

    analytics = get_analytics()

    outlet_perf = {
        "Supermarket\nType3": 3694,
        "Supermarket\nType1": 2316,
        "Supermarket\nType2": 1996,
        "Grocery\nStore": 340,
    }
    loc_perf = {"Tier 1": 2523, "Tier 2": 2279, "Tier 3": 2104}
    cat_perf = {
        "Seafood": 2687, "Starchy Foods": 2480, "Household": 2126,
        "Dairy": 2010, "Baking Goods": 1956, "Breads": 1891,
        "Meat": 1874, "Soft Drinks": 1840,
    }

    if analytics:
        outlet_perf_raw = analytics.get("outlet_performance", outlet_perf)
        outlet_perf = {k.replace("Supermarket ", "Supermarket\n"): v for k, v in outlet_perf_raw.items()}
        loc_perf = analytics.get("location_performance", loc_perf)
        cat_perf = analytics.get("top_item_categories", cat_perf)

    PURPLE = ["#7c3aed", "#8b5cf6", "#a78bfa", "#c4b5fd"]

    def style_ax(ax, title=""):
        ax.set_facecolor("none")
        ax.tick_params(colors="white", labelsize=8)
        if title:
            ax.set_title(title, color="white", fontsize=10, pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("rgba(255,255,255,0.15)")

    # Row 1
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 🏪 Avg Sales by Outlet Type")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fig.patch.set_alpha(0)
        style_ax(ax)
        keys = list(outlet_perf.keys())
        vals = list(outlet_perf.values())
        bars = ax.barh(keys, vals, color=PURPLE[:len(keys)])
        ax.set_xlabel("Avg Sales (₹)", color="white", fontsize=9)
        for bar, val in zip(bars, vals):
            ax.text(val + 30, bar.get_y() + bar.get_height() / 2,
                    f"₹{val:,}", va="center", color="white", fontsize=8)
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.markdown("### 📍 Avg Sales by Location Tier")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fig.patch.set_alpha(0)
        style_ax(ax)
        ax.bar(loc_perf.keys(), loc_perf.values(), color=PURPLE[:3])
        ax.set_ylabel("Avg Sales (₹)", color="white", fontsize=9)
        for i, (k, v) in enumerate(loc_perf.items()):
            ax.text(i, v + 30, f"₹{v:,}", ha="center", color="white", fontsize=9)
        st.pyplot(fig)
        plt.close(fig)

    # Row 2
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("### 🏷️ Top Product Categories")
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_alpha(0)
        style_ax(ax)
        cats = list(cat_perf.keys())
        sals = list(cat_perf.values())
        colors_cat = [PURPLE[i % len(PURPLE)] for i in range(len(cats))]
        ax.barh(cats[::-1], sals[::-1], color=colors_cat[::-1])
        ax.set_xlabel("Avg Sales (₹)", color="white", fontsize=9)
        st.pyplot(fig)
        plt.close(fig)

    with c4:
        st.markdown("### 🍩 Outlet Type Share")
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_alpha(0)
        labels = ["Type1\n(50%)", "Type3\n(20%)", "Type2\n(20%)", "Grocery\n(10%)"]
        sizes = [50, 20, 20, 10]
        wedge_props = {"linewidth": 2, "edgecolor": "rgba(15,12,41,0.8)"}
        ax.pie(sizes, labels=labels, colors=PURPLE, autopct="%1.0f%%",
               wedgeprops=wedge_props, textprops={"color": "white", "fontsize": 9})
        st.pyplot(fig)
        plt.close(fig)

    # Key insights
    st.markdown("---")
    st.markdown("### 💡 Key Business Insights")
    m1, m2, m3, m4 = st.columns(4)
    metrics = [
        (m1, "10×", "More revenue: Type3 vs Grocery"),
        (m2, "₹2,523", "Tier 1 avg sales"),
        (m3, "8-12%", "Sales lift per 2% visibility gain"),
        (m4, "40%", "More sales: Large vs Small outlet"),
    ]
    for col, val, label in metrics:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════
# PAGE: DATASET ANALYSIS
# ═════════════════════════════════════════════════════════
elif "Dataset" in page:
    st.markdown("## 📈 Dataset Analysis")
    df = st.session_state.get("uploaded_df")

    if df is None:
        st.markdown("""
        <div style="text-align:center;padding:3rem;color:rgba(255,255,255,0.4);">
            <div style="font-size:4rem">📁</div>
            <h3>Upload a CSV in the sidebar to begin</h3>
            <p>Supports Big Mart train/test datasets</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"**Dataset:** `{len(df):,} rows × {len(df.columns)} columns`")
        tab1, tab2, tab3, tab4 = st.tabs(["📋 Overview", "📊 Charts", "🔥 Heatmap", "❓ Missing Values"])

        def style_ax(ax, title=""):
            ax.set_facecolor("none")
            ax.tick_params(colors="white", labelsize=8)
            if title:
                ax.set_title(title, color="white", fontsize=10)
            for spine in ax.spines.values():
                spine.set_edgecolor("rgba(255,255,255,0.15)")

        with tab1:
            st.dataframe(df.head(50), use_container_width=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Data Types**")
                st.dataframe(df.dtypes.rename("dtype").reset_index(), use_container_width=True)
            with c2:
                st.markdown("**Numeric Statistics**")
                st.dataframe(df.describe().round(2), use_container_width=True)

        with tab2:
            if "Item_Outlet_Sales" in df.columns:
                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                fig.patch.set_alpha(0)
                for ax in axes:
                    ax.set_facecolor("none")
                axes[0].hist(df["Item_Outlet_Sales"].dropna(), bins=40,
                             color="#7c3aed", edgecolor="white", linewidth=0.4)
                style_ax(axes[0], "Sales Distribution")
                axes[0].set_xlabel("Sales (₹)", color="white", fontsize=9)

                if "Outlet_Type" in df.columns:
                    ot_avg = df.groupby("Outlet_Type")["Item_Outlet_Sales"].mean().sort_values()
                    ot_avg.plot(kind="barh", ax=axes[1], color="#a78bfa")
                    style_ax(axes[1], "Avg Sales by Outlet Type")
                st.pyplot(fig)
                plt.close(fig)

                if "Item_MRP" in df.columns:
                    fig2, ax2 = plt.subplots(figsize=(10, 4))
                    fig2.patch.set_alpha(0)
                    ax2.set_facecolor("none")
                    ax2.scatter(df["Item_MRP"], df["Item_Outlet_Sales"],
                                alpha=0.3, color="#7c3aed", s=8)
                    ax2.set_xlabel("Item MRP (₹)", color="white", fontsize=9)
                    ax2.set_ylabel("Sales (₹)", color="white", fontsize=9)
                    style_ax(ax2, "MRP vs Sales")
                    st.pyplot(fig2)
                    plt.close(fig2)
            else:
                st.info("No 'Item_Outlet_Sales' column found. Upload a training dataset.")

        with tab3:
            num_df = df.select_dtypes(include=np.number)
            if not num_df.empty:
                fig3, ax3 = plt.subplots(figsize=(10, 6))
                fig3.patch.set_alpha(0)
                ax3.set_facecolor("none")
                sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="RdPu",
                            ax=ax3, linewidths=0.5, annot_kws={"size": 9})
                ax3.set_title("Correlation Matrix", color="white", pad=10)
                ax3.tick_params(colors="white")
                st.pyplot(fig3)
                plt.close(fig3)
            else:
                st.info("No numeric columns found for correlation analysis.")

        with tab4:
            missing = df.isnull().sum()
            missing_pct = (df.isnull().mean() * 100).round(2)
            miss_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
            miss_df = miss_df[miss_df["Missing Count"] > 0].sort_values("Missing %", ascending=False)

            if miss_df.empty:
                st.success("✅ No missing values found in this dataset!")
            else:
                st.warning(f"⚠️ Found {len(miss_df)} columns with missing values")
                st.dataframe(miss_df, use_container_width=True)
                fig4, ax4 = plt.subplots(figsize=(8, 4))
                fig4.patch.set_alpha(0)
                ax4.set_facecolor("none")
                ax4.barh(miss_df.index, miss_df["Missing %"], color="#ef4444")
                ax4.set_xlabel("Missing %", color="white", fontsize=9)
                ax4.tick_params(colors="white")
                ax4.set_title("Missing Values by Column", color="white", fontsize=10)
                for spine in ax4.spines.values():
                    spine.set_edgecolor("rgba(255,255,255,0.15)")
                st.pyplot(fig4)
                plt.close(fig4)
