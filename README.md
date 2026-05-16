# Big Mart AI Sales Chatbot

A simple, fully local chatbot-style ML application for Big Mart Sales Prediction.
No API keys · No cloud AI · No LLM required.

## Tech Stack
- **Backend:** FastAPI + Uvicorn
- **Frontend:** Streamlit
- **ML Model:** XGBoost + Scikit-learn
- **Data:** Pandas + NumPy
- **Charts:** Matplotlib + Seaborn
- **Database:** MongoDB (optional)

## Quick Start

### 1. Create & activate virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate         # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model (auto-runs on first start too)
```bash
cd backend
python train_model.py
```

### 4. Start the FastAPI backend
```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 5. Start the Streamlit frontend (new terminal)
```bash
cd frontend
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Project Structure
```
chatbot/
├── backend/
│   ├── main.py          # FastAPI app + all routes
│   ├── chatbot.py       # Rule-based chatbot engine
│   ├── predictor.py     # XGBoost prediction wrapper
│   ├── preprocessing.py # Data cleaning & encoding
│   ├── train_model.py   # Model training script
│   └── model/
│       ├── bigmart_model.pkl
│       └── preprocessor.pkl
├── frontend/
│   └── app.py           # Streamlit UI
├── data/                # Put your CSV datasets here
├── uploads/             # Uploaded files saved here
├── requirements.txt
└── .env
```

## API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /api/chat | Send chat message |
| POST | /api/predict | Run sales prediction |
| POST | /api/upload | Upload CSV dataset |
| GET  | /api/analytics | Get benchmark analytics |
| POST | /api/train | Retrain model |
| GET  | /docs | Swagger UI |
