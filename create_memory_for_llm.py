import uuid
from pathlib import Path
from typing import List, Dict

from PyPDF2 import PdfReader
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from qdrant_client import QdrantClient, models


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = Path("data")

VECTORSTORE_DIR = Path("vectorstore")
QDRANT_PATH = VECTORSTORE_DIR / "qdrant_db"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "medical_documents"
VECTOR_SIZE = 384

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

BATCH_SIZE = 32
TOP_K = 5


# ==========================================
# 2. INITIALIZE EMBEDDING MODEL
# ==========================================

print("[+] Loading embedding model...")

model = SentenceTransformer(EMBED_MODEL_NAME)

print("[+] Embedding model loaded.")


# ==========================================
# 3. INITIALIZE LOCAL QDRANT DATABASE
# ==========================================

VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

client = QdrantClient(
    path=str(QDRANT_PATH)
)


def initialize_collection():

    if not client.collection_exists(COLLECTION_NAME):

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        print("[+] Qdrant collection created.")

    else:
        print("[+] Qdrant collection already exists.")


# ==========================================
# 4. PDF TEXT EXTRACTION
# ==========================================

def read_pdfs(data_dir: Path) -> List[Dict]:

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data folder not found: {data_dir.resolve()}"
        )

    pdfs = sorted(data_dir.glob("*.pdf"))

    if not pdfs:
        raise FileNotFoundError(
            f"No PDF files found in {data_dir.resolve()}"
        )

    docs = []

    for pdf in pdfs:

        try:
            reader = PdfReader(str(pdf))

            for page_num, page in enumerate(reader.pages, start=1):

                text = page.extract_text() or ""
                text = text.strip()

                if text:
                    docs.append({
                        "source": pdf.name,
                        "page": page_num,
                        "text": text
                    })

        except Exception as e:
            print(f"[!] Could not read {pdf.name}: {e}")

    print(f"[+] Loaded {len(docs)} PDF pages.")

    return docs


# ==========================================
# 5. RECURSIVE CHARACTER TEXT SPLITTING
# ==========================================

def docs_to_chunks(docs: List[Dict]) -> List[Dict]:

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            " ",
            ""
        ]
    )

    all_chunks = []

    for doc in docs:

        chunks = text_splitter.split_text(doc["text"])

        for chunk_index, chunk in enumerate(chunks):

            all_chunks.append({
                "source": doc["source"],
                "page": doc["page"],
                "chunk_index": chunk_index,
                "text": chunk
            })

    print(
        f"[+] Created {len(all_chunks)} chunks "
        f"from {len(docs)} pages."
    )

    return all_chunks


# ==========================================
# 6. GENERATE DOCUMENT EMBEDDINGS
# ==========================================

def embed_texts(texts: List[str]):

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


# ==========================================
# 7. INSERT CHUNKS INTO QDRANT
# ==========================================

def insert_chunks(chunks: List[Dict], embeddings):

    points = []

    for chunk, embedding in zip(chunks, embeddings):

        # Generate a deterministic ID for each chunk
        unique_key = (
            f"{chunk['source']}:"
            f"{chunk['page']}:"
            f"{chunk['chunk_index']}"
        )

        point_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, unique_key)
        )

        point = models.PointStruct(
            id=point_id,

            vector=embedding.tolist(),

            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk["page"],
                "chunk_index": chunk["chunk_index"]
            }
        )

        points.append(point)

    if points:

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

    print(f"[+] Inserted {len(points)} points into Qdrant.")


# ==========================================
# 8. GENERATE QUERY EMBEDDING
# ==========================================

def generate_query_embedding(query: str):

    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding


# ==========================================
# 9. SIMILARITY SEARCH
# ==========================================

def search_similar_chunks(query: str, top_k=TOP_K):

    query_embedding = generate_query_embedding(query)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=top_k,
        with_payload=True
    ).points

    retrieved_chunks = []

    for result in results:

        payload = result.payload or {}

        retrieved_chunks.append({
            "text": payload.get("text", ""),
            "source": payload.get("source", ""),
            "page": payload.get("page", 0),
            "score": result.score
        })

    return retrieved_chunks


# ==========================================
# 10. MAIN PIPELINE
# ==========================================

def main():

    initialize_collection()

    # Extract PDF text
    docs = read_pdfs(DATA_DIR)

    # Split documents into chunks
    chunks = docs_to_chunks(docs)

    if not chunks:
        print("[!] No chunks generated. Exiting.")
        return

    # Generate embeddings
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embed_texts(texts)

    # Store embeddings and metadata
    insert_chunks(chunks, embeddings)

    print("\n[+] Vectorstore build complete!")


if __name__ == "__main__":

    try:
        main()

    finally:
        client.close()
