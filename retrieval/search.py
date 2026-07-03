from pathlib import Path

import json
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"

DATA_DIR = Path("data")
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
METADATA_PATH = DATA_DIR / "metadata.json"
DOCUMENTS_PATH = DATA_DIR / "documents.json"

def load_index():
    """
    Load the precomputed embedding index and metadata.

    Returns:
        tuple[np.ndarray, list[dict]]:
            embeddings: (N, 384) normalized embedding matrix
            metadata: list of catalog entries
    """

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"Embeddings not found: {EMBEDDINGS_PATH}. "
            "Run build_embeddings.py first."
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata not found: {METADATA_PATH}. "
            "Run build_embeddings.py first."
        )
    if not DOCUMENTS_PATH.exists():
        raise FileNotFoundError(
            f"Documents not found: {DOCUMENTS_PATH}. "
            "Run build_embeddings.py first."
        )

    embeddings = np.load(EMBEDDINGS_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)

    if (
        len(embeddings) != len(metadata)
        or len(metadata) != len(documents)
    ):
        raise ValueError(
            "Embeddings, metadata and documents have inconsistent lengths."
        )

    return embeddings, metadata, documents

def load_model():
    """
    Load the sentence embedding model.

    Returns:
        SentenceTransformer
    """

    return SentenceTransformer(MODEL_NAME)

def embed_query(model, query):
    """
    Convert a natural language query into a normalized embedding.

    Args:
        model: Loaded SentenceTransformer model.
        query: User's search query.

    Returns:
        np.ndarray: Normalized query embedding.
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    embedding = model.encode(
        query.strip(),
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embedding

def semantic_search(query_embedding, embeddings, top_k=10):
    """
    Perform semantic search using cosine similarity.

    Args:
        query_embedding: Normalized query embedding.
        embeddings: Precomputed normalized catalog embeddings.
        top_k: Number of results to return.

    Returns:
        list[tuple[int, float]]:
            (catalog_index, similarity_score)
            sorted from highest similarity to lowest.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    similarities = embeddings @ query_embedding

    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [
        (int(index), float(similarities[index]))
        for index in top_indices
    ]

def search_catalog(query, model, embeddings, metadata,documents, top_k=20):
    """
    Search the SHL catalog using semantic similarity.

    Args:
        query: Natural language search query.
        model: Loaded SentenceTransformer model.
        embeddings: Precomputed catalog embeddings.
        metadata: Catalog metadata.
        top_k: Number of results to return.

    Returns:
        list[dict]:
            Ranked catalog entries with similarity scores.
    """

    query_embedding = embed_query(model, query)

    ranked_results = semantic_search(
        query_embedding=query_embedding,
        embeddings=embeddings,
        top_k=top_k
    )

    results = []

    for index, score in ranked_results:

        item = metadata[index].copy()

        item["document"] = documents[index]

        item["score"] = round(score, 4)

        results.append(item)

    return results


def main():

    embeddings, metadata, documents = load_index()

    model = load_model()

    print("SHL Semantic Search")
    print("Type 'exit' to quit.\n")

    while True:

        query = input("Query: ").strip()

        if query.lower() in {"exit", "quit"}:
            break

        results = search_catalog(
            query=query,
            model=model,
            embeddings=embeddings,
            metadata=metadata,
            documents=documents,
            top_k=10
        )

        print("\nTop Results")
        print("-" * 60)

        for i, item in enumerate(results, start=1):

            print(f"{i}. {item['name']}")
            print(f"   Score : {item['score']:.4f}")
            print(f"   URL   : {item['url']}\n")


if __name__ == "__main__":
    main()