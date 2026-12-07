import os
import re
from pathlib import Path
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
from functools import lru_cache

import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()


# ==========================================
# CONFIGURATION
# ==========================================

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

VECTOR_DIR = Path("vectorstore")
QDRANT_PATH = VECTOR_DIR / "qdrant_db"

COLLECTION_NAME = "medical_documents"

TOP_K = 4

# ==========================================
# EMBEDDING MODEL
# ==========================================

_embedder = None


def get_embedder():
    global _embedder

    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBED_MODEL_NAME)

    return _embedder


def embed_query(text: str) -> np.ndarray:
    model = get_embedder()

    vector = model.encode(
        [text],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    return vector


# ==========================================
# BM25 KEYWORD RETRIEVAL
# ==========================================

class BM25Index:

    def __init__(
        self,
        docs: List[Dict],
        k1: float = 1.5,
        b: float = 0.75
    ):

        self.k1 = k1
        self.b = b
        self.docs = docs

        self.doc_texts = [
            d.get("text", "") for d in docs
        ]

        self.N = len(self.doc_texts)

        self.doc_tokens = [
            self._tokenize(text)
            for text in self.doc_texts
        ]

        self.doc_lens = [
            len(tokens) for tokens in self.doc_tokens
        ]

        self.avg_dl = sum(self.doc_lens) / (self.N or 1)

        self.df = defaultdict(int)
        self.tfs = []

        for tokens in self.doc_tokens:

            tf = Counter(tokens)
            self.tfs.append(tf)

            for term in tf:
                self.df[term] += 1

        self.idf = {}

        for term, df in self.df.items():

            self.idf[term] = np.log(
                1 + (self.N - df + 0.5) / (df + 0.5)
            )

    def _tokenize(self, text: str):
        return re.findall(
            r"[a-z0-9]+(?:[./-][a-z0-9]+)*",
            text.lower()
        )
    
    def score(self, query: str) -> np.ndarray:

        query_tokens = self._tokenize(query)

        scores = np.zeros(self.N, dtype=np.float32)

        if not query_tokens:
            return scores

        for i, tf in enumerate(self.tfs):

            dl = self.doc_lens[i]

            denominator_norm = self.k1 * (
                1 - self.b + self.b * dl / (self.avg_dl or 1.0)
            )

            score = 0.0

            for term in query_tokens:

                if term not in tf or term not in self.idf:
                    continue

                frequency = tf[term]
                idf = self.idf[term]

                score += idf * (
                    frequency * (self.k1 + 1)
                ) / (
                    frequency + denominator_norm
                )

            scores[i] = score

        return scores


# ==========================================
# QDRANT CONNECTION
# ==========================================

@lru_cache(maxsize=1)
def get_qdrant_client():

    if not QDRANT_PATH.exists():
        raise FileNotFoundError(
            "Qdrant database not found. "
            "Run create_memory_for_llm.py first."
        )

    client = QdrantClient(
        path=str(QDRANT_PATH)
    )

    collections = client.get_collections().collections

    collection_names = [
        collection.name for collection in collections
    ]

    if COLLECTION_NAME not in collection_names:
        client.close()

        raise ValueError(
            f"Qdrant collection '{COLLECTION_NAME}' does not exist."
        )

    return client


# ==========================================
# LOAD DOCUMENTS FROM QDRANT
# ==========================================

@lru_cache(maxsize=1)
def load_vectorstore_and_indexes():

    client = get_qdrant_client()

    docs = []
    offset = None

    while True:

        records, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for record in records:

            payload = record.payload or {}

            docs.append({
                "id": str(record.id),
                "source": payload.get("source", "unknown"),
                "page": payload.get("page", "?"),
                "chunk_index": payload.get("chunk_index", 0),
                "text": payload.get("text", "")
            })

        if next_offset is None:
            break

        offset = next_offset

    if not docs:
        return None, None, None

    bm25 = BM25Index(docs)

    print(f"Loaded {len(docs)} chunks from Qdrant.")

    return client, docs, bm25


# ==========================================
# HYBRID RETRIEVAL
# ==========================================


def retrieve_documents(
    query: str,
    client: QdrantClient,
    docs: List[Dict],
    bm25: BM25Index = None,
    k: int = TOP_K
):
    if not query or not query.strip():
        return []

    if client is None or not docs:
        return []

    # 1. Generate query embedding
    query_vector = embed_query(query)

    # 2. Semantic retrieval using Qdrant
    semantic_limit = min(max(k * 5, 20), len(docs))

    semantic_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=semantic_limit,
        with_payload=True
    ).points

    # Store semantic rankings
    semantic_ranks = {
        str(point.id): rank
        for rank, point in enumerate(semantic_results, start=1)
    }

    semantic_scores = {
        str(point.id): float(point.score)
        for point in semantic_results
    }

    # 3. Keyword retrieval using BM25
    bm25_scores = (
        bm25.score(query)
        if bm25 is not None
        else np.zeros(len(docs), dtype=np.float32)
    )

    bm25_limit = min(max(k * 5, 20), len(docs))

    bm25_indices = np.argsort(-bm25_scores)

    bm25_indices = [
        i for i in bm25_indices
        if bm25_scores[i] > 0
    ][:bm25_limit]

    bm25_results = {
        docs[i]["id"]: float(bm25_scores[i])
        for i in bm25_indices
    }

    bm25_ranks = {
        docs[i]["id"]: rank
        for rank, i in enumerate(bm25_indices, start=1)
    }

    # 4. Merge candidates
    candidate_ids = (
        set(semantic_ranks.keys()) |
        set(bm25_ranks.keys())
    )

    docs_by_id = {
        doc["id"]: doc
        for doc in docs
    }

    # 5. Reciprocal Rank Fusion
    rrf_scores = {}

    for doc_id in candidate_ids:
        semantic_rank = semantic_ranks.get(doc_id)
        bm25_rank = bm25_ranks.get(doc_id)

        score = 0.0

        if semantic_rank is not None:
            score += 1 / (60 + semantic_rank)

        if bm25_rank is not None:
            score += 1 / (60 + bm25_rank)

        rrf_scores[doc_id] = score

    # 6. Sort by combined RRF score
    ranked_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )[:k]

    # 7. Return ranked documents
    results = []

    for doc_id in ranked_ids:
        results.append({
            "score": float(rrf_scores[doc_id]),
            "doc": docs_by_id[doc_id],
            "cosine": semantic_scores.get(doc_id, 0.0),
            "bm25": bm25_results.get(doc_id, 0.0)
        })

    return results


# ==========================================
# BUILD CONTEXT FOR LLM
# ==========================================

def build_context_from_results(results):

    context_parts = []
    sources = []

    for result in results:

        doc = result["doc"]

        source = doc.get("source", "unknown")
        page = doc.get("page", "?")
        text = doc.get("text", "")

        snippet = text.strip()

        context_parts.append(
            f"[{source} — page {page}]\n{snippet}"
        )

        sources.append(
            f"{source} (page {page}) — "
            f"score={result['score']:.3f}"
        )

    context = "\n\n".join(context_parts)

    return context, sources


# ==========================================
# DOCUMENT EXTRACTION
# ==========================================

def extract_text_from_pdf(file_obj: object) -> str:

    from PyPDF2 import PdfReader

    reader = PdfReader(file_obj)

    texts = []

    for page in reader.pages:

        text = page.extract_text() or ""
        text = text.strip()

        if text:
            texts.append(text)

    return "\n\n".join(texts)


def extract_text_from_image(file_obj: object) -> str:

    try:
        from PIL import Image
        import pytesseract

    except Exception as e:

        raise RuntimeError(
            "OCR (pytesseract + pillow) not available. "
            "Install them to use image analysis."
        ) from e

    image = Image.open(file_obj)

    text = pytesseract.image_to_string(image)

    return text


# ==========================================
# GROQ LLM CONNECTION
# ==========================================

def call_groq(
    prompt: str,
    model: str = "openai/gpt-oss-120b",
    max_tokens: int = 600
) -> str:

    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY", "")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not set in environment or .env file."
        )

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful medical assistant. "
                    "Use only the provided context."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.0,
        max_tokens=max_tokens
    )

    return response.choices[0].message.content


# ==========================================
# MODULE ENTRY POINT
# ==========================================

if __name__ == "__main__":

    print(
        "connect_memory_with_llm.py module. "
        "Import functions from this file in medibot.py"
    )
