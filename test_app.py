from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status" : "ok"}

def test_predict_billing():
    response = client.post("/predict", json = {"text" : "I was charged twice"})
    assert response.status_code == 200
    data = response.json()
    assert data["category"] == "Billing"
    assert data["priority"] in ["High", "Medium", "Low"]
    assert 0 <= data["confidence"] <= 1

def test_predict_account():
    response = client.post("/predict", json = {"text" : "I cannot log in to my account"})
    assert response.status_code == 200
    assert response.json()["category"] == "Account"

def test_empty_text_returns_422():
    response = client.post("/predict", json = {"text" : ""})
    assert response.status_code == 422

def test_spaces_only_returns_422():
    response = client.post("/predict", json = {"text" : "    "})
    assert response.status_code == 422

def test_missing_text_returns_422():
    response = client.post("/predict", json = {})
    assert response.status_code == 422

def test_predict_batch():
    body = {"tickets" : [{"text" : "the app keeps crashing"}, {"text" : "please send me the gst invoice"}]}
    response = client.post("/predict-batch", json=body)
    assert response.status_code == 200
    assert len(response.json()) == 2