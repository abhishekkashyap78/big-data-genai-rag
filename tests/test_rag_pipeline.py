import json
from unittest.mock import Mock

from src.rag_pipeline import index_is_ready


def test_index_is_not_ready_when_artifacts_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("src.rag_pipeline.INDEX_DIR", tmp_path)

    assert index_is_ready() is False


def test_index_is_ready_when_both_artifacts_exist(tmp_path, monkeypatch):
    monkeypatch.setattr("src.rag_pipeline.INDEX_DIR", tmp_path)
    (tmp_path / "analytics.faiss").write_bytes(b"index")
    (tmp_path / "metadata.json").write_text("[]", encoding="utf-8")

    assert index_is_ready() is True


def test_facts_mode_answers_highest_fare_without_ollama(tmp_path, monkeypatch):
    monkeypatch.setattr("src.rag_pipeline.INDEX_DIR", tmp_path)
    monkeypatch.setattr("src.rag_pipeline.RAG_ANSWER_MODE", "facts")
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            [
                {
                    "id": "payment_type_1",
                    "text": (
                        "Payment type 1 had 100 trips, an average fare of $10.00, "
                        "an average total charge of $15.00, and an average trip "
                        "distance of 2.00 miles."
                    ),
                },
                {
                    "id": "payment_type_2",
                    "text": (
                        "Payment type 2 had 50 trips, an average fare of $20.00, "
                        "an average total charge of $25.00, and an average trip "
                        "distance of 3.00 miles."
                    ),
                },
            ]
        ),
        encoding="utf-8",
    )
    retrieve = Mock()
    monkeypatch.setattr("src.rag_pipeline.retrieve", retrieve)

    from src.rag_pipeline import answer_question

    result = answer_question("Which payment type has the highest average fare?")
    distance_result = answer_question("Compare average trip distance by payment type.")
    count_result = answer_question("How many trips are recorded for each payment type?")

    assert result["answer"] == (
        "Payment type 2 has the highest average fare: $20.00 [payment_type_2]."
    )
    assert [citation["id"] for citation in result["citations"]] == [
        "payment_type_2"
    ]
    assert "Payment type 1: 2.00 miles" in distance_result["answer"]
    assert "Payment type 2: 3.00 miles" in distance_result["answer"]
    assert "Payment type 1: 100 trips" in count_result["answer"]
    assert "Payment type 2: 50 trips" in count_result["answer"]
    retrieve.assert_not_called()
