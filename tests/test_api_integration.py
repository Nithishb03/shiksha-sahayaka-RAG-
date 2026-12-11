"""Offline Flask API integration tests; all external services are replaced."""
import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.schemas.answer import Citation, RAGAnswer
from app.services.rag_service import RAGService
from app.services.llm_service import LLMService
from app.services.prompt_manager import PromptManager


class Store:
    def __init__(self, chunks, healthy=True):
        self.chunks = chunks
        self.healthy = healthy

    def similarity_search(self, **kwargs):
        return self.chunks

    def health_check(self):
        return self.healthy


class LLM:
    def __init__(self, answer):
        self.answer = answer

    def generate_rag(self, **kwargs):
        return SimpleNamespace(rag_answer=self.answer, prompt_tokens=2,
                               cached_tokens=0, completion_tokens=3,
                               cache_hit_rate=0.0)


def make_chunk(chunk_id="c1", text="Photosynthesis converts light energy into chemical energy.", score=0.9):
    return {"chunk_id": chunk_id, "doc_id": "doc1", "source_name": "biology.pdf",
            "page_number": 2, "text": text, "score": score}


def install_rag(app, chunks, answer):
    store = Store(chunks)
    app.rag_service = RAGService(vector_db=store, vector_service=store)
    app.llm_service = LLM(answer)


def test_health_reports_healthy_and_degraded(client, app):
    store = Store([], healthy=True)
    app.rag_service = SimpleNamespace(vector_service=store)
    response = client.get("/health")
    assert response.status_code == 200
    app.memory_service.healthy = False
    assert client.get("/health").status_code == 503
    app.memory_service.healthy = True
    store.healthy = False
    assert client.get("/health").status_code == 503


def test_chat_returns_grounded_answer_with_verified_citation(client, app):
    chunk = make_chunk()
    answer = RAGAnswer(answer="Photosynthesis stores energy.", grounded=True, citations=[
        Citation(chunk_id="c1", doc_id="fake", source_name="fake.pdf", page_number=99,
                 quote="Photosynthesis converts light energy into chemical energy.")])
    install_rag(app, [chunk], answer)
    data = client.post("/chat", json={"text": "What is photosynthesis?"}).get_json()
    assert data["grounded"] is True
    assert data["citations"][0]["source_name"] == "biology.pdf"
    assert data["citations"][0]["page_number"] == 2


def test_chat_fails_closed_for_empty_retrieval(client, app):
    install_rag(app, [], None)
    data = client.post("/chat", json={"text": "Question with no indexed evidence"}).get_json()
    assert data["grounded"] is False
    assert data["citations"] == []


@pytest.mark.parametrize("score", [0.0, 0.01])
def test_chat_fails_closed_for_empty_or_low_score_retrieval(client, app, score):
    install_rag(app, [make_chunk(score=score)], None)
    response = client.post("/chat", json={"text": "Explain an unrelated topic"})
    assert response.status_code == 200
    assert response.get_json()["grounded"] is False
    assert response.get_json()["citations"] == []


def test_chat_returns_conflicting_sources(client, app):
    first = make_chunk()
    second = make_chunk("c2", "A different source states that photosynthesis occurs only at night.")
    second.update(doc_id="doc2", source_name="notes.pdf", page_number=4)
    answer = RAGAnswer(answer="The sources disagree.", grounded=True, conflicting_sources=True,
        citations=[
            Citation(chunk_id="c1", doc_id="x", source_name="x", page_number=1,
                     quote=first["text"]),
            Citation(chunk_id="c2", doc_id="x", source_name="x", page_number=1,
                     quote=second["text"]),
        ])
    install_rag(app, [first, second], answer)
    data = client.post("/chat", json={"text": "Compare sources"}).get_json()
    assert data["grounded"] is True
    assert data["conflicting_sources"] is True
    assert len(data["citations"]) == 2


def test_malformed_llm_json_fails_closed_through_chat_api(client, app):
    chunk = make_chunk()
    store = Store([chunk])
    app.rag_service = RAGService(vector_db=store, vector_service=store)

    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(
                    content="NOT JSON: fabricated answer must not escape"
                ))],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

    llm = LLMService.__new__(LLMService)
    llm.config = SimpleNamespace(LLM_MODEL="test-model", LLM_MAX_TOKENS=100)
    llm.prompt_manager = PromptManager()
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    app.llm_service = llm
    data = client.post("/chat", json={"text": "Question"}).get_json()
    assert data["grounded"] is False
    assert data["citations"] == []
    assert "fabricated answer" not in data["text"].lower()


def test_ingest_success_and_temp_file_cleanup(client, app, monkeypatch):
    from langchain_core.documents import Document
    import app.services.document_loader as loader
    import app.services.text_splitter_service as splitter
    import app.services.vector_store_service as vector

    pages = [Document(page_content="PDF text", metadata={"doc_id": "d1"})]
    class FakeVector:
        document_name = "sample.pdf"
        def create_and_save_db(self, chunks, document_name=None):
            return self
    monkeypatch.setattr(loader.DocumentLoaderService, "load_single_pdf", lambda *a, **k: pages)
    monkeypatch.setattr(splitter.TextSplitterService, "chunk_documents", lambda p: [
        SimpleNamespace(metadata={"doc_id": "d1"})])
    monkeypatch.setattr(vector, "QdrantVectorStoreService", FakeVector)
    response = client.post("/ingest", headers={"X-API-Key": "test-ingest-key"},
                           data={"file": (io.BytesIO(b"%PDF-1.4 test"), "sample.pdf")},
                           content_type="multipart/form-data")
    assert response.status_code == 200
    assert list((__import__("pathlib").Path(app.config["UPLOAD_FOLDER"])).iterdir()) == []


def test_ingest_failure_also_cleans_temp_file(client, app, monkeypatch):
    import app.services.document_loader as loader
    monkeypatch.setattr(loader.DocumentLoaderService, "load_single_pdf",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad pdf")))
    response = client.post("/ingest", headers={"X-API-Key": "test-ingest-key"},
                           data={"file": (io.BytesIO(b"broken"), "broken.pdf")},
                           content_type="multipart/form-data")
    assert response.status_code == 500
    from pathlib import Path
    assert list(Path(app.config["UPLOAD_FOLDER"]).iterdir()) == []


def test_health_is_degraded_when_required_config_is_missing(client, app):
    store = Store([], healthy=True)
    app.rag_service = SimpleNamespace(vector_service=store)
    app.config["GROQ_API_KEY"] = ""
    response = client.get("/health")
    assert response.status_code == 503
    assert response.get_json()["configuration"] == "incomplete"
