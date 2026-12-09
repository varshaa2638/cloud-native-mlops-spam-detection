import pytest
from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def temp_incoming_file(tmp_path, monkeypatch):
    # send saved messages to a temporary file during tests
    monkeypatch.setenv("INCOMING_PATH", str(tmp_path / "incoming.csv"))


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}  # change to broken to test failure


def test_spam_message():
    response = client.post(
        "/predict",
        json={"message": "Congratulations! You won a free prize, click now"},
    )
    assert response.status_code == 200
    assert response.json()["label"] == "spam"


def test_normal_message():
    response = client.post("/predict", json={"message": "Are we meeting at 5 pm?"})
    assert response.status_code == 200
    assert response.json()["label"] == "ham"