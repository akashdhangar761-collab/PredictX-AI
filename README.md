# PredictX AI

A simple machine learning web app. Upload a CSV, train a model, and get predictions through a browser UI or a REST API.

**Stack:** FastAPI, scikit-learn, pandas, plain HTML/CSS/JS.

## Features

- CSV upload with validation and data preview
- Auto-detection of classification vs. regression (or choose manually)
- Three algorithms: Random Forest, Gradient Boosting, Linear/Logistic
- Automatic preprocessing: missing values, scaling, one-hot encoding
- Metrics and feature importance after training
- Single predictions with class probabilities
- Interactive API docs at `/docs`

## Project Structure

```
predictx-ai/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI app
│   │   ├── config.py        # Settings
│   │   ├── schemas.py       # Request/response models
│   │   ├── routes/          # upload, train, predict
│   │   ├── services/        # data and model logic
│   │   └── utils/           # helpers
│   ├── data/uploads/        # uploaded CSVs
│   ├── models/              # saved models
│   ├── tests/               # pytest tests
│   ├── pytest.ini
│   └── requirements.txt
└── frontend/
    ├── index.html
    ├── css/style.css
    └── js/app.js
```

## Setup (Windows PowerShell)

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional: copy the settings template from the project root.

```powershell
Copy-Item ..\.env.example ..\.env
```

## Run

From the `backend` folder with the virtual environment active:

```powershell
uvicorn app.main:app --reload
```

- App: http://127.0.0.1:8000/
- API docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/api/health

## Usage

1. **Upload** a CSV (at least 10 rows and 2 columns, max 10 MB).
2. **Train**: pick the target column, task type, and algorithm.
3. **Predict**: fill in the feature values and get a result.

## API

| Method | Endpoint             | Purpose                          |
|--------|----------------------|----------------------------------|
| POST   | `/api/upload`        | Upload a CSV, returns `file_id`  |
| POST   | `/api/train`         | Train a model, returns `model_id`|
| POST   | `/api/predict`       | Single prediction                |
| GET    | `/api/models`        | List saved models                |
| GET    | `/api/models/{id}`   | Model details and metrics        |
| GET    | `/api/health`        | Health check                     |

## Tests

```powershell
cd backend
pytest -v
```

## Configuration

Settings can be overridden in a `.env` file in the project root: `DEBUG`, `MAX_UPLOAD_MB`, `TEST_SIZE`, `RANDOM_STATE`, `CORS_ORIGINS`.

## Notes

- Python 3.13 works with the `>=` versions in `requirements.txt`.
- Uploaded files and trained models are stored locally and are not committed to Git.
- Set `CORS_ORIGINS` to your real frontend URL before deploying publicly.