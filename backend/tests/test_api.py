import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def make_classification_csv() -> bytes:
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 70, n),
            "income": rng.integers(20000, 120000, n),
            "city": rng.choice(["Mumbai", "Pune", "Thane"], n),
        }
    )
    df["bought"] = np.where(df["income"] > 70000, "yes", "no")
    return df.to_csv(index=False).encode()


def make_regression_csv() -> bytes:
    rng = np.random.default_rng(1)
    n = 80
    x1 = rng.normal(50, 10, n)
    x2 = rng.normal(20, 5, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "price": 3 * x1 + 2 * x2 + rng.normal(0, 1, n)})
    return df.to_csv(index=False).encode()


def upload(content: bytes, name: str = "data.csv"):
    return client.post("/api/upload", files={"file": (name, io.BytesIO(content), "text/csv")})


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_upload_rejects_non_csv():
    res = upload(b"hello", "notes.txt")
    assert res.status_code == 400


def test_upload_rejects_empty_file():
    res = upload(b"")
    assert res.status_code == 400


def test_upload_success():
    res = upload(make_classification_csv())
    assert res.status_code == 200
    body = res.json()
    assert body["rows"] == 60
    assert "bought" in body["columns"]
    assert len(body["preview"]) == 5


def test_train_unknown_file():
    res = client.post(
        "/api/train", json={"file_id": "file_doesnotexist", "target_column": "x"}
    )
    assert res.status_code == 404


def test_train_bad_target_column():
    file_id = upload(make_classification_csv()).json()["file_id"]
    res = client.post("/api/train", json={"file_id": file_id, "target_column": "nope"})
    assert res.status_code == 400


def test_full_classification_flow():
    file_id = upload(make_classification_csv()).json()["file_id"]

    train = client.post(
        "/api/train", json={"file_id": file_id, "target_column": "bought"}
    )
    assert train.status_code == 200
    body = train.json()
    assert body["task_type"] == "classification"
    assert 0.0 <= body["metrics"]["accuracy"] <= 1.0
    assert set(body["features"]) == {"age", "income", "city"}

    pred = client.post(
        "/api/predict",
        json={
            "model_id": body["model_id"],
            "inputs": {"age": 35, "income": 95000, "city": "Pune"},
        },
    )
    assert pred.status_code == 200
    out = pred.json()
    assert out["prediction"] in ("yes", "no")
    assert abs(sum(out["probabilities"].values()) - 1.0) < 0.01


def test_full_regression_flow():
    file_id = upload(make_regression_csv()).json()["file_id"]

    train = client.post(
        "/api/train",
        json={"file_id": file_id, "target_column": "price", "model_name": "linear"},
    )
    assert train.status_code == 200
    body = train.json()
    assert body["task_type"] == "regression"
    assert body["metrics"]["r2"] > 0.9

    pred = client.post(
        "/api/predict",
        json={"model_id": body["model_id"], "inputs": {"x1": 50, "x2": 20}},
    )
    assert pred.status_code == 200
    assert isinstance(pred.json()["prediction"], float)


def test_predict_unknown_model():
    res = client.post(
        "/api/predict", json={"model_id": "model_doesnotexist", "inputs": {"a": 1}}
    )
    assert res.status_code == 404


def test_predict_unknown_field():
    file_id = upload(make_regression_csv()).json()["file_id"]
    model_id = client.post(
        "/api/train", json={"file_id": file_id, "target_column": "price"}
    ).json()["model_id"]
    res = client.post(
        "/api/predict", json={"model_id": model_id, "inputs": {"bogus": 1}}
    )
    assert res.status_code == 400


def test_list_models():
    res = client.get("/api/models")
    assert res.status_code == 200
    assert isinstance(res.json(), list)