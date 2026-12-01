from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_reports_service_and_index_state(monkeypatch):
    monkeypatch.setattr("api.main.index_is_ready", lambda: False)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "index_ready": False}


def test_ask_requires_built_index(monkeypatch):
    monkeypatch.setattr("api.main.index_is_ready", lambda: False)

    response = client.post("/ask", json={"question": "Average fare by payment?"})

    assert response.status_code == 503
    assert "index is not ready" in response.json()["detail"]


def test_ask_returns_answer_and_citations(monkeypatch):
    monkeypatch.setattr("api.main.index_is_ready", lambda: True)
    monkeypatch.setattr(
        "api.main.answer_question",
        lambda question: {
            "answer": "Payment type 1 had the highest average fare [payment_type_1].",
            "citations": [{"id": "payment_type_1", "text": "Average fare is $12.50."}],
            "confidence": 0.82,
        },
    )

    response = client.post("/ask", json={"question": "Which payment has the highest fare?"})

    assert response.status_code == 200
    assert response.json()["citations"][0]["id"] == "payment_type_1"
    assert response.json()["confidence"] == 0.82


def test_ask_rejects_too_short_question():
    response = client.post("/ask", json={"question": "?"})

    assert response.status_code == 422
