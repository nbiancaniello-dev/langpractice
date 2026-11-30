"""RAG tests with fake models against the real local Postgres.

DeterministicFakeEmbedding hashes the text into a vector, so the same text always
gets the same vector but similar texts are not close. That's enough to test the
plumbing (split, store, search, chain), not semantic quality.
"""

import uuid
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app import db, llm, main, rag
from app.config import Settings, get_settings

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"
EXPECTED_FILES = sorted(p.name for p in DOCS_DIR.glob("*.md") if p.name != "README.md")

@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=768)


@pytest.fixture
def connection():
    """The app's Postgres; tests that need it are skipped when it's not running."""
    if not db.check_database():
        pytest.skip("needs the local Postgres (docker compose up -d db)")
    return get_settings().database_url


@pytest.fixture
def collection(embeddings, connection):
    """A throwaway `test_` collection, deleted after the test."""
    name = f"test_store_docs_{uuid.uuid4().hex[:8]}"
    yield name
    rag.get_vector_store(embeddings, connection, name).delete_collection()


def count_rows(connection: str, collection_name: str) -> int:
    with psycopg.connect(connection) as conn:
        row = conn.execute(
            """
            SELECT count(*) FROM langchain_pg_embedding e
            JOIN langchain_pg_collection c ON c.uuid = e.collection_id
            WHERE c.name = %s
            """,
            (collection_name,),
        ).fetchone()
    return row[0]


# --- Loading and splitting (no DB needed, but cheap) --------------------------


def test_load_documents_skips_readme():
    docs = rag.load_documents(DOCS_DIR)
    assert [d.metadata["source"] for d in docs] == EXPECTED_FILES


def test_split_keeps_source_and_headers():
    chunks = rag.split_documents(rag.load_documents(DOCS_DIR))
    assert len(chunks) > len(EXPECTED_FILES)
    assert all(c.metadata["source"] in EXPECTED_FILES for c in chunks)
    shipping = [c for c in chunks if c.metadata.get("h2") == "Envío a domicilio"]
    assert shipping and shipping[0].metadata["source"] == "envios-y-retiros.md"
    assert shipping[0].metadata["h1"] == "Envíos y retiros"


# --- Ingest -----------------------------------------------------------------


def test_ingest_counts(embeddings, connection, collection):
    result = rag.ingest_documents(DOCS_DIR, embeddings, connection, collection)
    expected_chunks = len(rag.split_documents(rag.load_documents(DOCS_DIR)))
    assert result == {"documents": len(EXPECTED_FILES), "chunks": expected_chunks}
    assert count_rows(connection, collection) == expected_chunks


def test_reingest_replaces_instead_of_duplicating(embeddings, connection, collection):
    first = rag.ingest_documents(DOCS_DIR, embeddings, connection, collection)
    second = rag.ingest_documents(DOCS_DIR, embeddings, connection, collection)
    assert first == second
    assert count_rows(connection, collection) == second["chunks"]


def test_ingest_fails_on_empty_dir(embeddings, connection, tmp_path):
    with pytest.raises(FileNotFoundError):
        rag.ingest_documents(tmp_path, embeddings, connection, "test_unused")


# --- Retrieve ---------------------------------------------------------------


def shipping_chunk_text() -> str:
    chunks = rag.split_documents(rag.load_documents(DOCS_DIR))
    return next(c.page_content for c in chunks if c.metadata.get("h2") == "Envío a domicilio")


def test_retrieve_finds_shipping_doc(embeddings, connection, collection):
    rag.ingest_documents(DOCS_DIR, embeddings, connection, collection)
    # Fake embeddings only match identical text, so query with the chunk itself.
    docs = rag.retrieve(
        shipping_chunk_text(), k=2,
        embeddings=embeddings, connection=connection, collection_name=collection,
    )
    assert len(docs) == 2
    assert docs[0].metadata["source"] == "envios-y-retiros.md"
    assert docs[0].metadata["h2"] == "Envío a domicilio"


# --- Answer -----------------------------------------------------------------


def test_answer_question_returns_answer_and_sources(embeddings, connection, collection):
    rag.ingest_documents(DOCS_DIR, embeddings, connection, collection)
    retriever = rag.build_retriever(embeddings, connection, collection, k=3)

    seen_prompts = []

    def fake_model(prompt_value):
        seen_prompts.append(prompt_value.to_messages())
        return AIMessage(content="El envío cuesta $2.500 y es gratis desde $40.000.")

    question = shipping_chunk_text()
    result = rag.answer_question(question, RunnableLambda(fake_model), retriever)

    assert result["answer"] == "El envío cuesta $2.500 y es gratis desde $40.000."
    assert result["sources"][0] == "envios-y-retiros.md"
    assert len(result["sources"]) == len(set(result["sources"]))
    # The retrieved chunks reach the model as context in the system message.
    system, human = seen_prompts[0]
    assert "Almacén La Esquina" in system.content
    assert "[envios-y-retiros.md]" in system.content
    assert human.content == question


def test_answer_question_works_with_a_chat_model(embeddings, connection, collection):
    rag.ingest_documents(DOCS_DIR, embeddings, connection, collection)
    retriever = rag.build_retriever(embeddings, connection, collection, k=4)
    chat_model = GenericFakeChatModel(messages=iter(["No tengo esa información."]))

    result = rag.answer_question("¿Venden helado?", chat_model, retriever)

    assert result["answer"] == "No tengo esa información."
    assert set(result["sources"]) <= set(EXPECTED_FILES)


def test_unique_sources_keeps_order():
    from langchain_core.documents import Document

    docs = [Document(page_content=str(i), metadata={"source": s}) for i, s in enumerate("abab")]
    assert rag.unique_sources(docs) == ["a", "b"]


# --- API --------------------------------------------------------------------

client = TestClient(main.app)


def test_ingest_endpoint_503_without_api_key(monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: Settings(google_api_key=""))
    res = client.post("/ingest")
    assert res.status_code == 503
    assert "GOOGLE_API_KEY" in res.json()["detail"]


def test_ingest_endpoint_returns_counts(monkeypatch, embeddings, connection, collection):
    settings = Settings(google_api_key="fake-key", docs_dir=str(DOCS_DIR), database_url=connection)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(llm, "get_embeddings", lambda _settings: embeddings)
    real_ingest = rag.ingest_documents
    monkeypatch.setattr(
        rag, "ingest_documents",
        lambda docs_dir, emb, conn: real_ingest(docs_dir, emb, conn, collection),
    )

    res = client.post("/ingest")

    assert res.status_code == 200
    assert res.json()["documents"] == len(EXPECTED_FILES)
    assert res.json()["chunks"] == count_rows(connection, collection)


def test_llm_factories_refuse_without_api_key():
    with pytest.raises(llm.GeminiNotConfiguredError):
        llm.get_embeddings(Settings(google_api_key=""))
    with pytest.raises(llm.GeminiNotConfiguredError):
        llm.get_chat_model(Settings(google_api_key=""))


def test_llm_factories_build_gemini_models():
    settings = Settings(google_api_key="fake-key")
    emb = llm.get_embeddings(settings)
    assert emb.model == settings.gemini_embedding_model
    assert emb.output_dimensionality == 768
    assert llm.get_chat_model(settings).model == settings.gemini_chat_model
