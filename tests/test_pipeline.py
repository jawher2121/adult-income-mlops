"""Unit tests for modular workflow."""

from app import EXAMPLE, app
from fastapi.testclient import TestClient
from model_pipeline import (
    CAT,
    NUM,
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def test_prepare():
    x_train, x_test, y_train, y_test = prepare_data()
    assert len(x_train) + len(x_test) == 32561
    assert set(y_train.unique()) == {0, 1}
    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)
    assert list(x_train.columns) == NUM + CAT
    assert not set(x_train.index).intersection(x_test.index)


def test_model_roundtrip(tmp_path):
    x_train, x_test, y_train, y_test = prepare_data()
    model = train_model(x_train, y_train)
    metrics = evaluate_model(model, x_test, y_test)
    assert 0 <= metrics["accuracy"] <= 1
    path = save_model(model, tmp_path / "model.joblib")
    assert (model.predict(x_test) == load_model(path).predict(x_test)).all()


def test_api_health():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/predict", json={}).status_code == 422


def test_api_prediction_from_saved_model(tmp_path, monkeypatch):
    x_train, _, y_train, _ = prepare_data()
    model_file = save_model(train_model(x_train, y_train), tmp_path / "model.joblib")
    monkeypatch.setattr("app.load_model", lambda: load_model(model_file))

    with TestClient(app) as client:
        response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["class"] in (0, 1)
    assert prediction["income"] == {0: "<=50K", 1: ">50K"}[prediction["class"]]
    assert 0 <= prediction["probability_over_50k"] <= 1


def test_api_missing_model(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.load_model", lambda: load_model(tmp_path / "missing.joblib")
    )

    with TestClient(app) as client:
        response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 503
    assert "python main.py train" in response.json()["detail"]
