import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = "all-MiniLM-L6-v2"

CATALOG_PATH = Path("catalog.json")

DATA_DIR = Path("data")
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
METADATA_PATH = DATA_DIR / "metadata.json"
DOCUMENTS_PATH = DATA_DIR / "documents.json"


# ============================================================
# LOAD
# ============================================================

def load_catalog():
    """Load SHL catalog."""

    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# VALIDATE
# ============================================================

def validate_catalog(catalog):
    """
    Clean catalog before embedding.

    - remove whitespace
    - replace None values
    - ensure list fields exist
    - skip invalid entries
    """

    cleaned = []

    for item in catalog:

        name = (item.get("name") or "").strip()

        if not name:
            continue

        cleaned.append({

            "entity_id": item.get("entity_id"),

            "name": name,

            "description": (item.get("description") or "").strip(),

            "keys": item.get("keys") or [],

            "job_levels": item.get("job_levels") or [],

            "languages": item.get("languages") or [],

            "duration": item.get("duration") or "",

            "adaptive": item.get("adaptive") or "",
            
            "remote": item.get("remote") or "",


            "url": item.get("link") or ""

        })

    return cleaned


# ============================================================
# DOCUMENT BUILDING
# ============================================================

def build_documents(catalog):
    """
    Convert each assessment into natural language text
    for semantic embedding.
    """

    documents = []

    for item in catalog:

        document = f"""
Assessment Name:
{item['name']}

Description:
{item['description']}

Assessment Categories:
{", ".join(item['keys'])}

Suitable Job Levels:
{", ".join(item['job_levels'])}

Duration:
{item['duration']}

Languages:
{", ".join(item['languages'])}

Adaptive:
{item['adaptive']}

Remote Testing:
{item['remote']}
""".strip()
        documents.append(document)

    return documents


# ============================================================
# MODEL
# ============================================================

def load_model():

    return SentenceTransformer(MODEL_NAME)


# ============================================================
# EMBEDDINGS
# ============================================================

def generate_embeddings(model, documents):

    embeddings = model.encode(
        documents,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    return embeddings


# ============================================================
# SAVE
# ============================================================

def save_embeddings(embeddings):

    DATA_DIR.mkdir(exist_ok=True)

    np.save(EMBEDDINGS_PATH, embeddings)


def save_metadata(catalog):

    metadata = []

    for item in catalog:

        metadata.append({

            "entity_id": item["entity_id"],

            "name": item["name"],

            "url": item["url"],

            "duration": item["duration"],

            "languages": item["languages"],

            "job_levels": item["job_levels"],

            "keys": item["keys"]

        })

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def save_documents(documents):

    with open(DOCUMENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2)


# ============================================================
# STATS
# ============================================================

def print_statistics(catalog, embeddings):

    print("\nEmbedding generation complete")
    print("-" * 40)
    print(f"Assessments : {len(catalog)}")
    print(f"Dimensions  : {embeddings.shape[1]}")
    print(f"Embeddings  : {EMBEDDINGS_PATH}")
    print(f"Metadata    : {METADATA_PATH}")
    print(f"Documents   : {DOCUMENTS_PATH}")


# ============================================================
# MAIN
# ============================================================

def main():

    catalog = load_catalog()

    catalog = validate_catalog(catalog)

    documents = build_documents(catalog)

    model = load_model()

    embeddings = generate_embeddings(model, documents)

    save_embeddings(embeddings)

    save_metadata(catalog)

    save_documents(documents)

    print_statistics(catalog, embeddings)


if __name__ == "__main__":
    main()