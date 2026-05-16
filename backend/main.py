"""
main.py
-------
Big Mart AI Sales Intelligence Chatbot — FastAPI Backend
Simple, clean API with no LLM / external AI dependencies.
"""

import io
import os
import sys
import logging
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ── path setup ────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from chatbot import BigMartChatbot, get_chatbot
from predictor import SalesPredictor
from preprocessing import analyze_dataframe
from train_model import train as train_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

UPLOADS_DIR = Path(__file__).parent.parent / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────
# App-level singletons
# ──────────────────────────────────────────────────────────

predictor: Optional[SalesPredictor] = None
chatbot: Optional[BigMartChatbot] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    global predictor, chatbot

    logger.info("Starting Big Mart AI Chatbot API ...")
    predictor = SalesPredictor()

    # Auto-train if model doesn't exist yet
    if not predictor.is_ready():
        logger.info("Model not found — training on synthetic data ...")
        try:
            metrics = train_model()
            predictor._load()
            logger.info("Auto-training complete: %s", metrics)
        except Exception as exc:
            logger.error("Auto-training failed: %s", exc)

    chatbot = get_chatbot()
    logger.info("Chatbot initialised. Model ready: %s", predictor.is_ready())

    yield

    logger.info("Shutting down ...")


# ──────────────────────────────────────────────────────────
# FastAPI application
# ──────────────────────────────────────────────────────────

app = FastAPI(
    title="Big Mart AI Sales Chatbot",
    description="Simple ML-powered retail analytics and sales prediction API",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────
# Pydantic Models
# ──────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, description="User message")
    session_id: Optional[str] = Field(default="default", description="Optional session ID")


class ChatResponse(BaseModel):
    response: str
    intent: str
    suggestions: list[str] = []
    session_id: str


class PredictionInput(BaseModel):
    Item_Identifier: str = Field(default="FDP10")
    Item_Weight: float = Field(default=12.0, ge=0, le=50)
    Item_Fat_Content: str = Field(default="Low Fat")
    Item_Visibility: float = Field(default=0.07, ge=0.0, le=1.0)
    Item_Type: str = Field(default="Snack Foods")
    Item_MRP: float = Field(default=150.0, ge=0, le=1000)
    Outlet_Identifier: str = Field(default="OUT049")
    Outlet_Establishment_Year: int = Field(default=1999, ge=1980, le=2024)
    Outlet_Size: str = Field(default="Medium")
    Outlet_Location_Type: str = Field(default="Tier 1")
    Outlet_Type: str = Field(default="Supermarket Type1")
    session_id: Optional[str] = None


class TrainRequest(BaseModel):
    data_path: Optional[str] = None


# ──────────────────────────────────────────────────────────
# Health & Info
# ──────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "Big Mart AI Sales Chatbot",
        "version": "2.0.0",
        "status": "running",
        "model_ready": predictor.is_ready() if predictor else False,
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "healthy",
        "model_ready": predictor.is_ready() if predictor else False,
    }


# ──────────────────────────────────────────────────────────
# Chat Routes
# ──────────────────────────────────────────────────────────

@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(req: ChatRequest):
    """Send a message and get a rule-based AI response."""
    if chatbot is None:
        raise HTTPException(status_code=503, detail="Chatbot not initialised.")
    try:
        result = chatbot.get_response(req.message)
        return ChatResponse(
            response=result["response"],
            intent=result["intent"],
            suggestions=result["suggestions"],
            session_id=req.session_id or "default",
        )
    except Exception as exc:
        logger.error("Chat error: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/chat/history", tags=["Chat"])
async def get_chat_history():
    """Get conversation history from current session."""
    if chatbot is None:
        raise HTTPException(status_code=503, detail="Chatbot not initialised.")
    return {"history": chatbot.get_history()}


@app.delete("/api/chat/history", tags=["Chat"])
async def clear_chat_history():
    """Clear conversation history."""
    if chatbot:
        chatbot.clear_history()
    return {"status": "cleared"}


# ──────────────────────────────────────────────────────────
# Prediction Routes
# ──────────────────────────────────────────────────────────

@app.post("/api/predict", tags=["Prediction"])
async def predict(req: PredictionInput):
    """Run XGBoost sales prediction."""
    if predictor is None or not predictor.is_ready():
        raise HTTPException(status_code=503, detail="Model not ready. Use POST /api/train first.")
    input_dict = req.model_dump(exclude={"session_id"})
    try:
        result = predictor.predict(input_dict)
        return {"status": "success", "input": input_dict, "result": result}
    except Exception as exc:
        logger.error("Prediction error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/model/status", tags=["Prediction"])
async def model_status():
    model_path = str(Path(__file__).parent / "model" / "bigmart_model.pkl")
    return {
        "ready": predictor.is_ready() if predictor else False,
        "model_path": model_path,
        "model_exists": Path(model_path).exists(),
    }


# ──────────────────────────────────────────────────────────
# Upload & Analysis
# ──────────────────────────────────────────────────────────

@app.post("/api/upload", tags=["Dataset"])
async def upload_dataset(
    file: UploadFile = File(...),
    session_id: Optional[str] = None,
):
    """Upload a CSV dataset and return analytics summary."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    try:
        content = await file.read()
        save_path = UPLOADS_DIR / file.filename
        save_path.write_bytes(content)

        df = pd.read_csv(io.BytesIO(content))
        summary = analyze_dataframe(df)

        return {
            "status": "success",
            "filename": file.filename,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "summary": summary,
        }
    except Exception as exc:
        logger.error("Upload error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ──────────────────────────────────────────────────────────
# Analytics
# ──────────────────────────────────────────────────────────

@app.get("/api/analytics", tags=["Analytics"])
async def get_analytics():
    """Return benchmark Big Mart analytics data."""
    return {
        "outlet_performance": {
            "Supermarket Type3": 3694,
            "Supermarket Type1": 2316,
            "Supermarket Type2": 1996,
            "Grocery Store": 340,
        },
        "location_performance": {
            "Tier 1": 2523,
            "Tier 2": 2279,
            "Tier 3": 2104,
        },
        "top_item_categories": {
            "Seafood": 2687,
            "Starchy Foods": 2480,
            "Household": 2126,
            "Dairy": 2010,
            "Baking Goods": 1956,
        },
        "model_ready": predictor.is_ready() if predictor else False,
    }


# ──────────────────────────────────────────────────────────
# Model Training
# ──────────────────────────────────────────────────────────

@app.post("/api/train", tags=["Model"])
async def retrain_model(req: TrainRequest, background_tasks: BackgroundTasks):
    """Trigger model retraining in the background."""

    def _train():
        global predictor
        try:
            metrics = train_model(data_path=req.data_path)
            if predictor:
                predictor._load()
            logger.info("Retrained: %s", metrics)
        except Exception as exc:
            logger.error("Training failed: %s", exc)

    background_tasks.add_task(_train)
    return {"status": "training_started", "message": "Model is being retrained in the background."}


# ──────────────────────────────────────────────────────────
# Global error handler
# ──────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error("Unhandled error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )
