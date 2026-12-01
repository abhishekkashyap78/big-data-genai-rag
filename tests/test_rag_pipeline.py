from src.rag_pipeline import index_is_ready


def test_index_is_not_ready_when_artifacts_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("src.rag_pipeline.INDEX_DIR", tmp_path)

    assert index_is_ready() is False


def test_index_is_ready_when_both_artifacts_exist(tmp_path, monkeypatch):
    monkeypatch.setattr("src.rag_pipeline.INDEX_DIR", tmp_path)
    (tmp_path / "analytics.faiss").write_bytes(b"index")
    (tmp_path / "metadata.json").write_text("[]", encoding="utf-8")

    assert index_is_ready() is True
