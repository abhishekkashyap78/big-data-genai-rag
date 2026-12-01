from unittest.mock import Mock

import pytest
import requests

from ui.api_client import ApiClientError, ask_api, get_api_health


def test_get_api_health_validates_and_normalizes_url(monkeypatch):
    response = Mock()
    response.json.return_value = {"status": "ok", "index_ready": True}
    monkeypatch.setattr("ui.api_client.requests.get", lambda url, timeout: response)

    result = get_api_health("http://localhost:8000/")

    assert result["index_ready"] is True
    response.raise_for_status.assert_called_once()


def test_ask_api_returns_answer_with_citations(monkeypatch):
    response = Mock()
    response.json.return_value = {
        "answer": "Payment type 1 is highest [payment_type_1].",
        "citations": [{"id": "payment_type_1", "text": "Average fare $12.50."}],
        "confidence": 0.81,
    }
    monkeypatch.setattr("ui.api_client.requests.post", lambda *args, **kwargs: response)

    result = ask_api("http://localhost:8000", "Which payment has the highest fare?")

    assert result["citations"][0]["id"] == "payment_type_1"
    assert result["confidence"] == 0.81


def test_ask_api_surfaces_backend_http_errors(monkeypatch):
    response = Mock()
    response.status_code = 503
    response.json.return_value = {"detail": "RAG index is not ready."}
    response.raise_for_status.side_effect = requests.HTTPError(response=response)
    monkeypatch.setattr("ui.api_client.requests.post", lambda *args, **kwargs: response)

    with pytest.raises(ApiClientError, match="RAG index is not ready"):
        ask_api("http://localhost:8000", "What is the average fare?")
