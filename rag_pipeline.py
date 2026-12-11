# rag_pipeline.py
# The core RAG logic. We build it step by step.

import hashlib
import io
import re
import time
import uuid

import chromadb
from google import genai
from google.genai import errors, types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config

def get_document_id(file_bytes: bytes) -> str:
    """
    Make a unique ID from the file's content (SHA-256 hash).
    The same PDF always gives the same ID, so we can detect duplicate uploads.
    """
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def clean_text(text: str) -> str:
    """Remove junk characters and extra whitespace from extracted text."""
    text = text.replace("\x00", "")          # null characters break databases
    text = re.sub(r"[ \t]+", " ", text)      # many spaces/tabs -> one space
    text = re.sub(r"\n{3,}", "\n\n", text)   # many blank lines -> one blank line
    return text.strip()


def extract_pages(file_bytes: bytes) -> list[dict]:
    """
    Read a PDF (as bytes) and return one dict per non-empty page:
        [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}, ...]
    Page numbers start at 1, like in a PDF viewer.
    Raises ValueError with a friendly message if the PDF cannot be used.
    """
    # 1) Open the PDF
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as e:
        raise ValueError(f"This file is not a valid PDF or is corrupted ({e}).")

    # 2) Handle password-protected PDFs
    if reader.is_encrypted:
        try:
            # Many "encrypted" PDFs just have an empty password
            if reader.decrypt("") == 0:
                raise ValueError("This PDF is password-protected. Please upload an unlocked copy.")
        except ValueError:
            raise
        except Exception:
            raise ValueError("This PDF is encrypted and could not be opened.")

    # 3) Extract text page by page, keeping the page number
    pages = []
    try:
        for index, page in enumerate(reader.pages):
            text = clean_text(page.extract_text() or "")
            if text:                                   # skip empty pages
                pages.append({"page": index + 1, "text": text})
    except Exception as e:
        raise ValueError(f"Failed while reading the PDF text ({e}).")

    # 4) No text at all -> probably a scanned (image-only) PDF
    if not pages:
        raise ValueError(
            "No readable text found. This looks like a scanned or image-based PDF. "
            "OCR is not supported yet; please upload a text-based PDF."
        )

    return pages


def create_chunks(pages: list[dict], filename: str, doc_id: str) -> list[dict]:
    """
    Split each page's text into chunks and attach metadata to every chunk.
    We split page by page, so a chunk never crosses a page boundary and
    its page number is always correct.

    Returns a list like:
        [{"id": "uuid...", "text": "...", "metadata": {
            "source": "notes.pdf", "page": 1, "doc_id": "bfeaae...", "chunk_index": 0}}, ...]
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],   # try paragraphs first, then lines, words, characters
    )

    chunks = []
    chunk_index = 0  # running number of the chunk within this document

    for page in pages:
        for piece in splitter.split_text(page["text"]):
            piece = piece.strip()
            if not piece:                      # skip empty pieces
                continue
            chunks.append({
                "id": str(uuid.uuid4()),       # unique ID for ChromaDB
                "text": piece,
                "metadata": {
                    "source": filename,        # which PDF
                    "page": page["page"],      # which page (starts at 1)
                    "doc_id": doc_id,          # lets us filter by document later
                    "chunk_index": chunk_index,
                },
            })
            chunk_index += 1

    if not chunks:
        raise ValueError("No text chunks could be created from this PDF.")

    return chunks


# ======================================================================
# EMBEDDINGS (Gemini Embedding 2)
# ======================================================================

_client = None  # created once and reused


def get_client() -> genai.Client:
    """Create the Gemini client the first time it is needed, then reuse it."""
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def _embed_batch(texts: list[str]) -> list[list[float]]:
    """
    Send ONE request that embeds several texts and return one vector per text.

    IMPORTANT: with gemini-embedding-2, a plain list of strings is merged into a
    SINGLE vector. To get one vector per text, each text must be wrapped in its
    own types.Content object (done below).
    """
    contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts]

    for attempt in range(config.EMBED_MAX_RETRIES + 1):
        try:
            response = get_client().models.embed_content(
                model=config.EMBEDDING_MODEL,
                contents=contents,
                config=types.EmbedContentConfig(
                    output_dimensionality=config.EMBEDDING_DIMENSIONS
                ),
            )
            vectors = [list(e.values) for e in response.embeddings]

            # Safety check: we must get exactly one vector per text
            if len(vectors) != len(texts):
                raise RuntimeError(
                    f"Expected {len(texts)} embeddings but got {len(vectors)}."
                )
            return vectors

        except errors.APIError as e:
            # 429 = rate limit, 500/503 = temporary server problem -> wait and retry
            retryable = e.code in (429, 500, 503)
            if retryable and attempt < config.EMBED_MAX_RETRIES:
                wait = config.EMBED_RETRY_BASE_DELAY * (2 ** attempt)
                time.sleep(wait)
                continue
            if e.code == 429:
                raise RuntimeError(
                    "Gemini free-tier rate limit reached. Please wait a minute and try again."
                )
            if e.code in (400, 401, 403):
                raise RuntimeError(f"Gemini rejected the request (check your API key): {e}")
            raise RuntimeError(f"Gemini embedding API error: {e}")


def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Embed document chunks. Returns one 768-number vector per chunk, in the same order.
    Uses the document prefix recommended for gemini-embedding-2.
    """
    if not texts:
        raise ValueError("No texts to embed.")
    if any(not t or not t.strip() for t in texts):
        raise ValueError("Cannot embed empty text.")

    prefixed = [f"title: none | text: {t}" for t in texts]

    all_vectors = []
    for start in range(0, len(prefixed), config.EMBED_BATCH_SIZE):
        batch = prefixed[start:start + config.EMBED_BATCH_SIZE]
        all_vectors.extend(_embed_batch(batch))
        if start + config.EMBED_BATCH_SIZE < len(prefixed):
            time.sleep(1)  # small pause between batches to respect free-tier limits
    return all_vectors


def embed_query(question: str) -> list[float]:
    """
    Embed a user's question with the SAME model and dimensions as the documents,
    but with the question-answering prefix.
    """
    if not question or not question.strip():
        raise ValueError("The question is empty.")
    return _embed_batch([f"task: question answering | query: {question.strip()}"])[0]



# ======================================================================
# CHROMADB (vector storage)
# ======================================================================

_collection = None  # created once and reused


def get_collection():
    """
    Open (or create) the persistent ChromaDB collection.
    - PersistentClient saves data in the chroma_db/ folder, so it survives restarts.
    - "space": "cosine" makes Chroma use cosine distance (its default is L2).
    - embedding_function=None: we always pass our own Gemini embeddings,
      so Chroma must never use its built-in default embedding model.
    """
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
        _collection = client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
    return _collection


def document_exists(doc_id: str) -> bool:
    """True if any chunk of this document is already stored."""
    result = get_collection().get(where={"doc_id": doc_id}, limit=1, include=["metadatas"])
    return len(result["ids"]) > 0


def store_chunks(chunks: list[dict], embeddings: list[list[float]]) -> None:
    """Save chunks + their Gemini embeddings into ChromaDB."""
    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings must match.")

    collection = get_collection()
    batch_size = 500  # add in groups to stay far below Chroma's batch limit
    for start in range(0, len(chunks), batch_size):
        part = slice(start, start + batch_size)
        collection.add(
            ids=[c["id"] for c in chunks[part]],               # UUIDs
            embeddings=embeddings[part],                       # Gemini vectors
            documents=[c["text"] for c in chunks[part]],       # original chunk text
            metadatas=[c["metadata"] for c in chunks[part]],   # source, page, doc_id...
        )


def ingest_pdf(filename: str, file_bytes: bytes) -> dict:
    """
    Full ingestion for one PDF:
    fingerprint -> skip if already stored -> extract -> chunk -> embed -> store.
    Returns {"doc_id", "filename", "chunks", "status"} where status is "added" or "duplicate".
    Nothing is saved unless ALL embeddings succeed, so a failure never leaves half a document.
    """
    doc_id = get_document_id(file_bytes)

    if document_exists(doc_id):
        return {"doc_id": doc_id, "filename": filename, "chunks": 0, "status": "duplicate"}

    pages = extract_pages(file_bytes)
    chunks = create_chunks(pages, filename=filename, doc_id=doc_id)
    embeddings = embed_documents([c["text"] for c in chunks])
    store_chunks(chunks, embeddings)

    return {"doc_id": doc_id, "filename": filename, "chunks": len(chunks), "status": "added"}


def list_documents() -> list[dict]:
    """Return one summary per stored document: doc_id, filename, chunk count, page count."""
    data = get_collection().get(include=["metadatas"])
    summary = {}
    for meta in data["metadatas"]:
        entry = summary.setdefault(
            meta["doc_id"],
            {"doc_id": meta["doc_id"], "filename": meta["source"], "chunks": 0, "pages": 0},
        )
        entry["chunks"] += 1
        entry["pages"] = max(entry["pages"], meta["page"])
    return sorted(summary.values(), key=lambda d: d["filename"].lower())


def delete_document(doc_id: str) -> None:
    """Remove every chunk that belongs to one document."""
    get_collection().delete(where={"doc_id": doc_id})


    # ======================================================================
# RETRIEVAL (find the most relevant chunks for a question)
# ======================================================================

def retrieve(question: str, doc_ids: list[str] | None = None, top_k: int = config.TOP_K) -> list[dict]:
    """
    Find the top_k chunks most similar to the question.

    question : the user's question (plain text)
    doc_ids  : optional list of document IDs; if given, search ONLY inside those documents
    top_k    : how many chunks to return

    Returns a list (best match first) of dicts:
        {"text", "source", "page", "doc_id", "chunk_index", "distance", "similarity"}
    """
    collection = get_collection()
    if collection.count() == 0:
        return []                                   # nothing uploaded yet

    # 1) Turn the question into a 768-number vector (same model as the chunks)
    question_vector = embed_query(question)

    # 2) Build an optional metadata filter
    where = None
    if doc_ids:
        where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}

    # 3) Ask ChromaDB for the nearest chunks (cosine distance, lower = closer)
    results = collection.query(
        query_embeddings=[question_vector],         # OUR Gemini vector, not Chroma's own model
        n_results=min(top_k, collection.count()),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    # 4) Convert Chroma's nested lists into a simple list of dicts
    retrieved = []
    for text, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        retrieved.append({
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "doc_id": meta["doc_id"],
            "chunk_index": meta["chunk_index"],
            "distance": round(distance, 4),
            "similarity": round(1 - distance, 4),   # easier to read than distance
        })
    return retrieved


# ======================================================================
# PROMPT + ANSWER GENERATION
# ======================================================================

def build_prompt(question: str, chunks: list[dict]) -> str:
    """Combine the retrieved chunks and the user's question into one prompt string."""
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        blocks.append(f"[Source {number}: {chunk['source']}, page {chunk['page']}]\n{chunk['text']}")
    context = "\n\n".join(blocks)
    return f"CONTEXT:\n{context}\n\nQUESTION:\n{question.strip()}\n\nANSWER:"


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Send the system prompt + chunks + question to Gemini and return the answer text."""
    if not chunks:
        return "No documents are available to search. Please upload a PDF first."

    prompt = build_prompt(question, chunks)

    for attempt in range(config.LLM_MAX_RETRIES + 1):
        try:
            response = get_client().models.generate_content(
                model=config.LLM_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=config.SYSTEM_PROMPT),
            )
            answer = (response.text or "").strip()
            if not answer:
                raise RuntimeError(
                    "Gemini returned an empty answer (it may have been blocked by a safety filter). "
                    "Try rephrasing your question."
                )
            return answer

        except errors.APIError as e:
            retryable = e.code in (429, 500, 503)
            if retryable and attempt < config.LLM_MAX_RETRIES:
                time.sleep(config.EMBED_RETRY_BASE_DELAY * (2 ** attempt))
                continue
            if e.code == 429:
                raise RuntimeError("Gemini free-tier rate limit reached. Please wait a minute and try again.")
            if e.code in (400, 401, 403):
                raise RuntimeError(f"Gemini rejected the request (check your API key): {e}")
            raise RuntimeError(f"Gemini answer API error: {e}")


def answer_question(question: str, doc_ids: list[str] | None = None) -> dict:
    """
    The one function the UI will call.
    Retrieves the top chunks, asks Gemini, and returns:
        {"answer": "...", "sources": [chunk dicts with source, page, text, similarity...]}
    """
    chunks = retrieve(question, doc_ids=doc_ids)
    answer = generate_answer(question, chunks)
    return {"answer": answer, "sources": chunks}


