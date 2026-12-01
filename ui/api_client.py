"""Small HTTP client for the local RAG API."""

from typing import Any

import requests


class ApiClientError(RuntimeError):
    """An API request failed or returned a response in an unexpected shape."""


def _error_detail(response: requests.Response) -> str:
    """Extract a useful detail string from an HTTP error response."""
    try:
        payload = response.json()
    except ValueError:
        return response.text or f"API request failed with HTTP {response.status_code}."
    if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
        return payload["detail"]
    return f"API request failed with HTTP {response.status_code}."


def _get_json(response: requests.Response, action: str) -> dict[str, Any]:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise ApiClientError(_error_detail(response)) from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise ApiClientError(f"The API returned invalid JSON while {action}.") from exc
    if not isinstance(payload, dict):
        raise ApiClientError(f"The API returned an invalid response while {action}.")
    return payload


def get_api_health(api_url: str) -> dict[str, Any]:
    """Return a validated health response from the API."""
    base_url = api_url.strip().rstrip("/")
    if not base_url:
        raise ApiClientError("Enter an API base URL in the sidebar.")
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
    except requests.RequestException as exc:
        raise ApiClientError(f"Could not connect to the API at {base_url}.") from exc

    payload = _get_json(response, "checking API health")
    if payload.get("status") != "ok" or not isinstance(
        payload.get("index_ready"), bool
    ):
        raise ApiClientError("The API returned an invalid health response.")
    return payload


def ask_api(api_url: str, question: str) -> dict[str, Any]:
    """Submit a question and validate the answer/citations response."""
    base_url = api_url.strip().rstrip("/")
    if not base_url:
        raise ApiClientError("Enter an API base URL in the sidebar.")
    try:
        response = requests.post(
            f"{base_url}/ask",
            json={"question": question},
            timeout=120,
        )
    except requests.RequestException as exc:
        raise ApiClientError(f"Could not reach the API at {base_url}.") from exc

    payload = _get_json(response, "asking a question")
    answer = payload.get("answer")
    citations = payload.get("citations")
    confidence = payload.get("confidence")
    if (
        not isinstance(answer, str)
        or not isinstance(citations, list)
        or not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= confidence <= 1
        or any(
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("text"), str)
            for item in citations
        )
    ):
        raise ApiClientError("The API returned an invalid answer response.")

    return {
        "answer": answer,
        "citations": citations,
        "confidence": float(confidence),
    }
