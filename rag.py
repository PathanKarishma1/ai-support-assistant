"""Core RAG pipeline (Day 3): ingest -> chunk -> embed -> store -> retrieve -> generate.

New in Day 3:
  * Hybrid search: vector (semantic) + BM25 (keyword), merged with Reciprocal Rank Fusion.
  * Cross-encoder reranker: re-scores the merged candidates against the question.
  * Search mode is switchable: "vector", "hybrid" or "hybrid_rerank".
    Set it in .env with SEARCH_MODE=... (default: hybrid_rerank).
"""
import logging
import os
import re
from pathlib import Path

# Some cloud servers ship an old sqlite3 that ChromaDB rejects; use a newer one if installed.
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

load_dotenv()

# On Streamlit Community Cloud, settings live in "Secrets" instead of a .env file
try:
    import streamlit as st
    for _key in ("GEMINI_API_KEY", "GEMINI_MODEL", "SEARCH_MODE", "MIN_SIMILARITY"):
        if _key in st.secrets and _key not in os.environ:
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass  # no secrets configured (normal when running locally with a .env file)

# Hide the harmless "non-text parts / thought_signature" warnings from Gemini
logging.getLogger("google_genai.types").setLevel(logging.ERROR)

DATA_DIR = Path("data")
DB_DIR = "chroma_db"
COLLECTION = "support_docs"

CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 150     # characters shared between neighbouring chunks
TOP_K = 4               # how many chunks are finally used
CANDIDATES = 20         # how many chunks each search method proposes
RERANK_POOL = 8         # how many fused candidates go to the reranker
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.30"))  # below this -> "I don't know"
HISTORY_TURNS = 3       # how many previous Q&A pairs are used for follow-ups
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid_rerank")
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

MODES = ("vector", "hybrid", "hybrid_rerank")
NOT_FOUND = "I couldn't find this in our documents. Please contact human support."

DATA_DIR.mkdir(exist_ok=True)

# Embedding model runs locally and is free
try:
    _embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
except Exception:
    # sentence-transformers (PyTorch) is not installed, e.g. on a lightweight cloud install.
    # ChromaDB's default is the SAME all-MiniLM-L6-v2 model running on ONNX, without PyTorch.
    _embed_fn = embedding_functions.DefaultEmbeddingFunction()
_db = chromadb.PersistentClient(path=DB_DIR)


def get_collection():
    return _db.get_or_create_collection(
        name=COLLECTION,
        embedding_function=_embed_fn,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection():
    """Delete everything from the vector database (used by the Reset button)."""
    try:
        _db.delete_collection(COLLECTION)
    except Exception:
        pass
    _bm25_cache["count"] = -1


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Split text into overlapping chunks so context isn't cut mid-idea."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def ingest_pdf(path: Path) -> int:
    """Read a PDF, chunk each page, embed and store. Returns number of chunks."""
    collection = get_collection()
    reader = PdfReader(str(path))
    ids, docs, metas = [], [], []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{path.name}-p{page_no}-c{i}")
            docs.append(chunk)
            metas.append({"source": path.name, "page": page_no})
    if docs:
        collection.upsert(ids=ids, documents=docs, metadatas=metas)
    _bm25_cache["count"] = -1  # force the keyword index to rebuild
    return len(docs)


def ingest_all() -> dict:
    """Ingest every PDF in the data/ folder."""
    return {p.name: ingest_pdf(p) for p in sorted(DATA_DIR.glob("*.pdf"))}


# ------------------------------------------------------------ keyword search
_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for",
    "and", "or", "if", "do", "does", "did", "i", "my", "me", "we", "you", "your", "it", "its",
    "can", "will", "what", "how", "when", "where", "which", "who", "this", "that", "with",
    "from", "by", "as", "so", "than", "then", "there", "have", "has", "had", "get", "got",
}


def tokenize(text: str):
    """Lowercase words, drop filler words, and strip a plural 's' (returns -> return)."""
    tokens = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t in _STOP:
            continue
        if len(t) > 4 and t.endswith("ies"):
            t = t[:-3] + "y"            # policies -> policy
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                  # returns -> return
        tokens.append(t)
    return tokens


_bm25_cache = {"count": -1, "bm25": None, "ids": [], "docs": [], "metas": []}


def _bm25_index():
    """Build (or reuse) the BM25 keyword index over every stored chunk."""
    collection = get_collection()
    n = collection.count()
    if n != _bm25_cache["count"]:
        data = collection.get(include=["documents", "metadatas"])
        _bm25_cache["ids"] = data["ids"]
        _bm25_cache["docs"] = data["documents"]
        _bm25_cache["metas"] = data["metadatas"]
        corpus = [tokenize(d) for d in data["documents"]]
        _bm25_cache["bm25"] = BM25Okapi(corpus) if corpus else None
        _bm25_cache["count"] = n
    return _bm25_cache


def _bm25_search(question: str, n: int):
    idx = _bm25_index()
    tokens = tokenize(question)
    if idx["bm25"] is None or not tokens:
        return []
    scores = idx["bm25"].get_scores(tokens)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
    return [
        {
            "id": idx["ids"][i],
            "text": idx["docs"][i],
            "source": idx["metas"][i]["source"],
            "page": idx["metas"][i]["page"],
            "bm25": float(scores[i]),
        }
        for i in order
        if scores[i] > 0
    ]


# ------------------------------------------------------------ vector search
def _vector_search(question: str, n: int):
    """Semantic search. 'score' is cosine similarity (1.0 = identical meaning)."""
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []
    res = collection.query(query_texts=[question], n_results=min(n, total))
    results = []
    for id_, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append(
            {
                "id": id_,
                "text": doc,
                "source": meta["source"],
                "page": meta["page"],
                "score": round(1 - dist, 3),
            }
        )
    return results


# ------------------------------------------------------------ fusion + rerank
def rrf_fuse(rankings, k: int = 60):
    """Reciprocal Rank Fusion.

    rankings: a list of ranked id-lists (best first), one per search method.
    Each id earns 1 / (k + rank) from every list it appears in; ids that rank
    well in BOTH lists end up on top. Returns [(id, fused_score), ...] best first.
    """
    fused = {}
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, start=1):
            fused[id_] = fused.get(id_, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


_reranker = None
_reranker_failed = False


def rerank(question: str, candidates):
    """Re-score candidates with a cross-encoder that reads question + chunk together."""
    global _reranker, _reranker_failed
    if _reranker_failed or not candidates:
        return candidates
    try:
        if _reranker is None:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder(RERANK_MODEL)
        scores = _reranker.predict([(question, c["text"]) for c in candidates])
        for c, s in zip(candidates, scores):
            c["rerank"] = round(float(s), 3)
        return sorted(candidates, key=lambda c: c["rerank"], reverse=True)
    except Exception as e:  # e.g. model could not be downloaded
        _reranker_failed = True
        print(f"[warning] reranker unavailable ({e}); using hybrid order instead")
        return candidates


def retrieve(question: str, k: int = TOP_K, mode: str = None):
    """Return the top-k chunks. Each has 'score' (cosine similarity) for the
    'I don't know' check; hybrid modes may also add 'bm25' and 'rerank'."""
    mode = mode or SEARCH_MODE
    if mode == "vector":
        return _vector_search(question, k)

    vec = _vector_search(question, CANDIDATES)
    kw = _bm25_search(question, CANDIDATES)

    by_id = {r["id"]: r for r in vec}
    for r in kw:
        if r["id"] in by_id:
            by_id[r["id"]]["bm25"] = r["bm25"]
        else:
            # found by keywords only; cosine similarity unknown -> 0.0
            by_id[r["id"]] = {**r, "score": 0.0}

    fused = rrf_fuse([[r["id"] for r in vec], [r["id"] for r in kw]])
    pool = RERANK_POOL if mode == "hybrid_rerank" else k
    candidates = [by_id[id_] for id_, _ in fused][:pool]

    if mode == "hybrid_rerank":
        candidates = rerank(question, candidates)
    return candidates[:k]


# ---------------------------------------------------------------- small talk
_GREETING = re.compile(
    r"^\s*(hi+|hello+|hey+|hii+|good\s+(morning|afternoon|evening)|namaste)\W*$", re.I
)
_THANKS = re.compile(r"^\s*(thanks?|thank\s*you|thx|ty|ok(ay)?\s*thanks?)\W*$", re.I)
_BYE = re.compile(r"^\s*(bye+|goodbye|see\s*you|good\s*night)\W*$", re.I)


def small_talk_reply(text: str):
    """Return a canned reply for greetings/thanks/bye, otherwise None."""
    if _GREETING.match(text):
        return ("Hello! I'm the ShopEase support assistant. "
                "Ask me about returns, refunds, shipping, warranty, offers or your account.")
    if _THANKS.match(text):
        return "You're welcome! Let me know if you need anything else."
    if _BYE.match(text):
        return "Goodbye! Have a great day."
    return None


# ---------------------------------------------------------------- LLM calls
_client = None


def _generate(prompt: str) -> str:
    """Call Gemini and return the text."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = _client.models.generate_content(model=MODEL, contents=prompt)
    return (response.text or "").strip()


def format_history(history, turns: int = HISTORY_TURNS) -> str:
    """Turn the last few chat messages into plain text for the rewrite prompt."""
    recent = history[-(turns * 2):]
    lines = []
    for m in recent:
        who = "Customer" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {m['content']}")
    return "\n".join(lines)


REWRITE_PROMPT = """Given the chat history and the customer's latest message, rewrite the
latest message as ONE standalone question that makes sense without the history.
Replace words like "it", "that", "those" or "what about X" with the actual subject.
Only use the history if the latest message cannot be understood without it.
If the latest message is already a complete question on its own, even if it has typos
or changes the topic, return it unchanged (you may fix obvious typos).
Return ONLY the question, nothing else.

Chat history:
{history}

Latest message: {question}
Standalone question:"""


_FOLLOWUP_START = re.compile(r"^\s*(and|also|then|but|so|what about|how about|what if|same for)\b", re.I)
_PRONOUNS = re.compile(r"\b(it|its|that|this|those|these|they|them)\b", re.I)


def needs_rewrite(question: str) -> bool:
    """Does this message depend on earlier chat? Complete questions are left untouched."""
    return bool(
        len(question.split()) <= 3
        or _FOLLOWUP_START.match(question)
        or _PRONOUNS.search(question)
    )


def rewrite_question(question: str, history) -> str:
    """Make a follow-up question standalone so retrieval can find the right chunks."""
    if not history or not needs_rewrite(question):
        return question
    try:
        rewritten = _generate(
            REWRITE_PROMPT.format(history=format_history(history), question=question)
        )
        if rewritten and len(rewritten) < 400:
            return rewritten.splitlines()[0].strip()
    except Exception:
        pass
    return question


PROMPT = """You are a customer support assistant for a company.
Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly:
"I couldn't find this in our documents. Please contact human support."
Keep the answer short and clear.

Context:
{context}

Question: {question}
Answer:"""


def answer(question: str, history=None, mode: str = None):
    """Full RAG: small talk -> rewrite -> retrieve -> relevance check -> generate.

    Returns (reply, sources, standalone_question).
    """
    talk = small_talk_reply(question)
    if talk:
        return talk, [], question

    standalone = rewrite_question(question, history or [])

    hits = [h for h in retrieve(standalone, mode=mode) if h["score"] >= MIN_SIMILARITY]
    if not hits:
        return NOT_FOUND, [], standalone

    context = "\n\n".join(
        f"[{h['source']} p.{h['page']}] {h['text']}" for h in hits
    )
    try:
        reply = _generate(PROMPT.format(context=context, question=standalone))
    except Exception as e:
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            reply = "The AI service is busy right now (rate limit). Please try again in a minute."
        elif "404" in msg or "NOT_FOUND" in msg:
            reply = ("The AI model name is not available. "
                     "Update GEMINI_MODEL in your .env file and restart the app.")
        elif "API key" in msg or "401" in msg or "403" in msg or "PERMISSION" in msg:
            reply = "There is a problem with the API key. Check GEMINI_API_KEY in your .env file."
        else:
            reply = "Something went wrong while generating the answer. Please try again."
        return reply, [], standalone
    return (reply or NOT_FOUND), hits, standalone
