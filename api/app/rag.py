"""Retrieval-augmented generation (RAG) over the store's Markdown documents.

Three steps, each a LangChain building block:

1. Ingest: load the Markdown files, split them into chunks (MarkdownHeaderTextSplitter
   + RecursiveCharacterTextSplitter), embed them and store them in Postgres with
   PGVector.
2. Retrieve: turn the vector store into a retriever that returns the chunks most
   similar to a question.
3. Answer: an LCEL chain (prompt | chat model | parser) that answers only from the
   retrieved chunks and reports which files it used.

Models and connections are passed in, so tests can use fakes.
"""

from functools import lru_cache
from operator import itemgetter
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_postgres import PGVector
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langsmith import traceable
from sqlalchemy import Engine, create_engine, inspect, text

COLLECTION_NAME = "store_docs"

# Markdown headers become chunk metadata (e.g. {"h1": "Envíos y retiros", "h2": "Envío a domicilio"}).
HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


# --- Ingest -----------------------------------------------------------------


def sqlalchemy_url(database_url: str) -> str:
    """PGVector uses SQLAlchemy, which needs the driver in the URL (psycopg 3)."""
    for prefix in ("postgresql://", "postgres://"):
        if database_url.startswith(prefix):
            return "postgresql+psycopg://" + database_url[len(prefix) :]
    return database_url


@lru_cache
def get_engine(database_url: str) -> Engine:
    """One pooled SQLAlchemy engine per database, shared by every PGVector instance.

    Passing a URL string to PGVector would create a new engine (and pool) each time.
    """
    return create_engine(sqlalchemy_url(database_url), pool_pre_ping=True)


def load_documents(docs_dir: str | Path) -> list[Document]:
    """Read every Markdown file in `docs_dir` except README.md, one Document per file."""
    paths = sorted(
        p for p in Path(docs_dir).glob("*.md") if p.name.lower() != "readme.md"
    )
    return [
        Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
        for p in paths
    ]


def split_documents(docs: list[Document]) -> list[Document]:
    """Split by Markdown headers first, then cut long sections to CHUNK_SIZE.

    Headers are kept both in the text (strip_headers=False, so each chunk says what
    it is about) and as metadata. Every chunk keeps the file name in `source`.
    """
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON, strip_headers=False
    )
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks: list[Document] = []
    for doc in docs:
        sections = header_splitter.split_text(doc.page_content)
        for section in sections:
            section.metadata = {**section.metadata, **doc.metadata}
        chunks.extend(size_splitter.split_documents(sections))
    return chunks


def get_vector_store(
    embeddings: Embeddings,
    connection: str,
    collection_name: str = COLLECTION_NAME,
    *,
    pre_delete_collection: bool = False,
) -> PGVector:
    """Open the PGVector collection (its tables are created on first use)."""
    return PGVector(
        embeddings=embeddings,
        connection=get_engine(connection),
        collection_name=collection_name,
        pre_delete_collection=pre_delete_collection,
        use_jsonb=True,
    )


# Not a LangChain Runnable, so LangSmith wouldn't see it on its own. @traceable makes
# indexing its own trace (a no-op when tracing is off). Only the folder and
# collection are logged, not the embeddings client or the connection string.
@traceable(
    name="ingest_documents",
    run_type="chain",
    process_inputs=lambda inputs: {
        "docs_dir": str(inputs.get("docs_dir")),
        "collection_name": inputs.get("collection_name", COLLECTION_NAME),
    },
)
def ingest_documents(
    docs_dir: str | Path,
    embeddings: Embeddings,
    connection: str,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, int]:
    """Load, split, embed and store the documents. Returns {documents, chunks}.

    The collection is dropped and rebuilt (pre_delete_collection=True), so
    ingesting twice replaces the chunks instead of duplicating them.
    """
    docs = load_documents(docs_dir)
    if not docs:
        raise FileNotFoundError(f"No Markdown documents found in {docs_dir}")
    chunks = split_documents(docs)
    store = get_vector_store(
        embeddings, connection, collection_name, pre_delete_collection=True
    )
    store.add_documents(chunks)
    return {"documents": len(docs), "chunks": len(chunks)}


def count_chunks(connection: str, collection_name: str = COLLECTION_NAME) -> int:
    """Number of stored chunks in a collection (0 if PGVector's tables don't exist yet)."""
    engine = get_engine(connection)
    if not inspect(engine).has_table("langchain_pg_embedding"):
        return 0
    with engine.connect() as conn:
        return conn.execute(
            text(
                """
                SELECT count(*) FROM langchain_pg_embedding e
                JOIN langchain_pg_collection c ON c.uuid = e.collection_id
                WHERE c.name = :name
                """
            ),
            {"name": collection_name},
        ).scalar_one()


def ensure_ingested(
    docs_dir: str | Path,
    embeddings: Embeddings,
    connection: str,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, int] | None:
    """Ingest the documents only if the collection is empty.

    Returns the ingest counts, or None when the collection already had chunks.
    The API calls this before the first chat, so no manual `POST /ingest` is needed.
    """
    if count_chunks(connection, collection_name) > 0:
        return None
    return ingest_documents(docs_dir, embeddings, connection, collection_name)


# --- Retrieve ---------------------------------------------------------------


def build_retriever(
    embeddings: Embeddings,
    connection: str,
    collection_name: str = COLLECTION_NAME,
    k: int = 4,
) -> BaseRetriever:
    """A vector store becomes a Runnable retriever: question in, top-k chunks out."""
    store = get_vector_store(embeddings, connection, collection_name)
    return store.as_retriever(search_kwargs={"k": k})


def retrieve(
    question: str,
    k: int = 4,
    *,
    embeddings: Embeddings | None = None,
    connection: str | None = None,
    collection_name: str = COLLECTION_NAME,
) -> list[Document]:
    """Return the k chunks closest to `question`. Defaults to Gemini and the app's DB."""
    if embeddings is None or connection is None:
        from app.config import get_settings
        from app.llm import get_embeddings

        settings = get_settings()
        embeddings = embeddings or get_embeddings(settings)
        connection = connection or settings.database_url
    return build_retriever(embeddings, connection, collection_name, k).invoke(question)


# --- Answer -----------------------------------------------------------------

SYSTEM_PROMPT = """Sos el asistente de Almacén La Esquina, un almacén de barrio en Buenos Aires.
Respondé la pregunta usando solamente la información del contexto, que viene de los documentos de la tienda.
Si la respuesta no está en el contexto, decí que no tenés esa información en los documentos de la tienda y no inventes nada.
Respondé en español rioplatense (usá "vos"), de forma breve y clara.

Contexto:
{context}"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{question}")]
)


def format_docs(docs: list[Document]) -> str:
    """Join the chunks into one context string, each tagged with its file name."""
    return "\n\n---\n\n".join(
        f"[{d.metadata.get('source', '?')}]\n{d.page_content}" for d in docs
    )


def unique_sources(docs: list[Document]) -> list[str]:
    """File names of the chunks, without duplicates, in retrieval order."""
    return list(dict.fromkeys(d.metadata["source"] for d in docs if "source" in d.metadata))


def build_answer_chain(chat_model: BaseChatModel | Runnable, retriever: BaseRetriever) -> Runnable:
    """LCEL: {question} -> {question, docs} -> {question, docs, answer}.

    The retriever and the answer step are both Runnables, composed with `|` and
    `.assign()`. Keeping `docs` in the output is what lets us return the sources.
    """
    answer_step = (
        RunnablePassthrough.assign(context=itemgetter("docs") | RunnableLambda(format_docs))
        | ANSWER_PROMPT
        | chat_model
        | StrOutputParser()
    )
    return RunnablePassthrough.assign(
        docs=itemgetter("question") | retriever
    ).assign(answer=answer_step)


def answer_question(
    question: str, chat_model: BaseChatModel | Runnable, retriever: BaseRetriever
) -> dict[str, Any]:
    """Answer `question` from the documents. Returns {answer, sources}.

    Plain inputs and a plain dict output, so a LangGraph node can call it directly.
    """
    result = build_answer_chain(chat_model, retriever).invoke({"question": question})
    return {"answer": result["answer"], "sources": unique_sources(result["docs"])}
