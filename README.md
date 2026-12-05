# PredictX AI
![CI](https://github.com/Akash-tech27/predictx-ai/actions/workflows/ci.yml/badge.svg)
No-code machine learning web app and REST API. Upload a CSV, train a model, and get predictions with class probabilities in seconds.

**[Live demo](https://predictx-ai.onrender.com)** · **[API docs](https://predictx-ai.onrender.com/docs)**

> The demo runs on a free tier, so the first load can take about a minute to wake up. Uploaded files and trained models are cleared on restart.

![Demo](docs/images/demo.gif)

| Home | Train | Predict |
|---|---|---|
| ![Home](docs/images/home.png) | ![Train](docs/images/train.png) | ![Predict](docs/images/predict.png) |

## What it does

- Validates CSV uploads (size, row and column checks) and shows a data preview
- Detects classification vs. regression automatically, or lets you choose
- Trains Random Forest, Gradient Boosting, or Linear/Logistic models
- Preprocesses data automatically: missing values, scaling, one-hot encoding
- Reports metrics and feature importance after training
- Serves single predictions with class probabilities through a browser UI or REST API

## Tech stack

Python · FastAPI · scikit-learn · pandas · Pydantic · pytest · HTML/CSS/JavaScript

## Architecture

Browser UI → FastAPI routes → services (data, model) → scikit-learn Pipeline → saved models

Routes stay thin, business logic lives in services, Pydantic validates every request, and settings are read from environment variables.

## API

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/api/upload` | Upload a CSV, returns `file_id` |
| POST | `/api/train` | Train a model, returns `model_id` and metrics |
| POST | `/api/predict` | Single prediction |
| GET | `/api/models` | List saved models |
| GET | `/api/models/{id}` | Model details and metrics |
| GET | `/api/health` | Health check |

## Run locally (Windows PowerShell)

    cd backend
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    uvicorn app.main:app --reload

Open http://127.0.0.1:8000/ (API docs at `/docs`).

## Tests

    cd backend
    pytest -v

## Configuration

Copy `.env.example` to `.env` and adjust: `DEBUG`, `MAX_UPLOAD_MB`, `TEST_SIZE`, `RANDOM_STATE`, `CORS_ORIGINS`.

## Roadmap

- [ ] Docker and GitHub Actions CI
- [ ] User accounts and PostgreSQL storage
- [ ] Background training jobs for large files
- [ ] Cross-validation and SHAP explanations
- [ ] MLflow experiment tracking
- [ ] Batch prediction and downloadable results