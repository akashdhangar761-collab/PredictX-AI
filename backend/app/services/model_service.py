import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import settings
from app.services.data_service import load_dataframe
from app.utils.helpers import detect_task_type, generate_id, to_python

MODEL_NAMES = ("random_forest", "linear", "gradient_boosting")


def _make_estimator(model_name: str, task_type: str):
    if model_name == "random_forest":
        cls = RandomForestClassifier if task_type == "classification" else RandomForestRegressor
        return cls(n_estimators=100, random_state=settings.random_state, n_jobs=-1)
    if model_name == "gradient_boosting":
        cls = GradientBoostingClassifier if task_type == "classification" else GradientBoostingRegressor
        return cls(random_state=settings.random_state)
    if model_name == "linear":
        if task_type == "classification":
            return LogisticRegression(max_iter=1000)
        return LinearRegression()
    raise HTTPException(
        status_code=400,
        detail=f"Unknown model_name. Choose from: {', '.join(MODEL_NAMES)}",
    )


def _prepare_features(df: pd.DataFrame, numeric: list, categorical: list) -> pd.DataFrame:
    """Coerce columns so numeric are numbers and categorical are strings (NaN kept)."""
    out = df.copy()
    for c in numeric:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in categorical:
        s = out[c]
        out[c] = s.where(s.isna(), s.astype(str))
    return out[numeric + categorical]


def _build_pipeline(numeric: list, categorical: list, estimator) -> Pipeline:
    num_pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers = []
    if numeric:
        transformers.append(("num", num_pipe, numeric))
    if categorical:
        transformers.append(("cat", cat_pipe, categorical))
    prep = ColumnTransformer(transformers)
    return Pipeline([("prep", prep), ("model", estimator)])


def _feature_importance(pipeline: Pipeline, numeric: list, categorical: list) -> dict:
    """Importance per ORIGINAL column (one-hot columns are summed back)."""
    model = pipeline.named_steps["model"]
    names = pipeline.named_steps["prep"].get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float))
        if values.ndim > 1:
            values = values.mean(axis=0)
    else:
        return {}

    totals = {c: 0.0 for c in numeric + categorical}
    for name, val in zip(names, values):
        if name.startswith("num__"):
            totals[name[5:]] += float(val)
        elif name.startswith("cat__"):
            rest = name[5:]
            matches = [c for c in categorical if rest.startswith(f"{c}_")]
            if matches:
                totals[max(matches, key=len)] += float(val)

    total_sum = sum(totals.values()) or 1.0
    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    return {k: round(v / total_sum, 4) for k, v in ranked}


def _model_path(model_id: str):
    if not model_id.replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid model_id.")
    return settings.model_dir / f"{model_id}.joblib"


def train_model(file_id: str, target_column: str, task_type: str | None, model_name: str) -> dict:
    df = load_dataframe(file_id)

    if target_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Target column '{target_column}' not found in the file.",
        )

    df = df.dropna(subset=[target_column])
    if len(df) < 10:
        raise HTTPException(
            status_code=400,
            detail="Need at least 10 rows with a non-empty target to train.",
        )

    y = df[target_column]
    X = df.drop(columns=[target_column])

    # Drop empty columns and ID-like text columns (every value unique)
    drop_cols = []
    for c in X.columns:
        if X[c].isna().all():
            drop_cols.append(c)
        elif X[c].dtype == "object" and X[c].nunique() == len(X):
            drop_cols.append(c)
    X = X.drop(columns=drop_cols)

    if X.shape[1] == 0:
        raise HTTPException(status_code=400, detail="No usable feature columns found.")

    numeric = list(X.select_dtypes(include="number").columns)
    categorical = [c for c in X.columns if c not in numeric]
    X = _prepare_features(X, numeric, categorical)

    if task_type is None:
        task_type = detect_task_type(y)
    if task_type not in ("classification", "regression"):
        raise HTTPException(
            status_code=400,
            detail="task_type must be 'classification' or 'regression'.",
        )

    if task_type == "regression" and not pd.api.types.is_numeric_dtype(y):
        raise HTTPException(
            status_code=400,
            detail="Regression needs a numeric target column.",
        )
    if task_type == "classification":
        y = y.astype(str) if not pd.api.types.is_numeric_dtype(y) else y

    stratify = None
    if task_type == "classification" and y.value_counts().min() >= 2:
        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=stratify,
    )

    pipeline = _build_pipeline(numeric, categorical, _make_estimator(model_name, task_type))

    try:
        pipeline.fit(X_train, y_train)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Training failed: {exc}")

    preds = pipeline.predict(X_test)

    if task_type == "classification":
        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, average="weighted", zero_division=0),
            "recall": recall_score(y_test, preds, average="weighted", zero_division=0),
            "f1": f1_score(y_test, preds, average="weighted", zero_division=0),
        }
    else:
        metrics = {
            "r2": r2_score(y_test, preds),
            "mae": mean_absolute_error(y_test, preds),
            "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        }
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}

    features = numeric + categorical
    importance = _feature_importance(pipeline, numeric, categorical)
    model_id = generate_id("model")

    joblib.dump(
        {
            "pipeline": pipeline,
            "model_id": model_id,
            "task_type": task_type,
            "model_name": model_name,
            "target_column": target_column,
            "features": features,
            "numeric": numeric,
            "categorical": categorical,
            "metrics": metrics,
        },
        _model_path(model_id),
    )

    return {
        "model_id": model_id,
        "task_type": task_type,
        "model_name": model_name,
        "target_column": target_column,
        "features": features,
        "metrics": metrics,
        "feature_importance": importance,
    }


def _load_bundle(model_id: str) -> dict:
    path = _model_path(model_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Model not found.")
    return joblib.load(path)


def predict(model_id: str, inputs: dict) -> dict:
    bundle = _load_bundle(model_id)
    features = bundle["features"]

    unknown = [k for k in inputs if k not in features]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown input fields: {unknown}. Expected: {features}",
        )

    row = {f: inputs.get(f, np.nan) for f in features}
    X = _prepare_features(pd.DataFrame([row]), bundle["numeric"], bundle["categorical"])

    pipeline = bundle["pipeline"]
    result = to_python(pipeline.predict(X)[0])

    probabilities = None
    if bundle["task_type"] == "classification" and hasattr(pipeline, "predict_proba"):
        classes = pipeline.named_steps["model"].classes_
        probs = pipeline.predict_proba(X)[0]
        probabilities = {str(c): round(float(p), 4) for c, p in zip(classes, probs)}

    return {"model_id": model_id, "prediction": result, "probabilities": probabilities}


def get_model_info(model_id: str) -> dict:
    b = _load_bundle(model_id)
    return {
        "model_id": b["model_id"],
        "task_type": b["task_type"],
        "model_name": b["model_name"],
        "target_column": b["target_column"],
        "features": b["features"],
        "metrics": b["metrics"],
    }


def list_models() -> list[dict]:
    infos = []
    for path in sorted(settings.model_dir.glob("model_*.joblib")):
        try:
            infos.append(get_model_info(path.stem))
        except Exception:
            continue
    return infos