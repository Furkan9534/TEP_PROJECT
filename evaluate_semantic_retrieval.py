
from pathlib import Path
import csv
import re
import requests
import numpy as np
from sentence_transformers import CrossEncoder

# ---------------- Configuration ----------------

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "embeddinggemma"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

PROJECT_DIR = Path(
    r"C:\Users\Furkan-KALKAN\Desktop\TEP_PROJECT"
)
KB_DIR = PROJECT_DIR / "knowledge_base"
OUTPUT_CSV = PROJECT_DIR / "semantic_retrieval_results.csv"
TOP_K = 10

# ---------------- Test set ----------------
# target_id is the ground-truth label, not part of the question.
# Questions deliberately do not contain IDV identifiers.

tests = [
    (1, "Which step disturbance changes the A-to-C feed ratio while keeping B composition constant in Stream 4?"),
    (2, "Which step disturbance changes component B composition while the A-to-C ratio remains constant in Stream 4?"),
    (3, "Which step fault affects the temperature of the D feed entering through Stream 2?"),
    (4, "Which step disturbance affects the reactor cooling-water inlet temperature?"),
    (5, "Which step disturbance affects the condenser cooling-water inlet temperature?"),
    (6, "Which step fault involves a loss of the A feed entering through Stream 1?"),
    (7, "Which step disturbance involves a loss of pressure in the C header?"),
    (8, "Which random disturbance affects the composition of the feed mixture?"),
    (9, "Which random fault changes the temperature of the D feed in Stream 2?"),
    (10, "Which random disturbance affects the C feed temperature in Stream 4?"),
    (11, "Which random fault affects the reactor cooling-water inlet temperature?"),
    (12, "Which random fault affects the condenser cooling-water inlet temperature?"),
    (13, "Which disturbance represents a slow drift in reaction kinetics?"),
    (14, "Which fault involves sticking of the reactor cooling-water valve?"),
    (15, "Which fault involves sticking of the condenser cooling-water valve?"),
    (21, "Which fault entry describes a valve position held constant in Stream 4, without specifying its fault type?"),
]

# ---------------- Load knowledge base ----------------

chunks = []

for file_path in sorted(KB_DIR.glob("*.txt")):
    content = file_path.read_text(encoding="utf-8")

    for paragraph in content.split("\n\n"):
        paragraph = paragraph.strip()
        if paragraph:
            chunks.append({
                "text": paragraph,
                "source": file_path.name
            })

if not chunks:
    raise RuntimeError(f"No text documents found in {KB_DIR}")

# ---------------- Embeddings ----------------

def get_embeddings(texts):
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=180
    )
    response.raise_for_status()
    return response.json()["embeddings"]

print("Creating knowledge-base embeddings...")

vectors = np.asarray(
    get_embeddings([chunk["text"] for chunk in chunks]),
    dtype=np.float32
)

vectors /= np.maximum(
    np.linalg.norm(vectors, axis=1, keepdims=True),
    1e-12
)

# ---------------- Retrieval ----------------

def retrieve(question, top_k=TOP_K):
    query_vector = np.asarray(
        get_embeddings([question])[0],
        dtype=np.float32
    )

    query_vector /= max(np.linalg.norm(query_vector), 1e-12)

    scores = vectors @ query_vector
    indices = np.argsort(scores)[::-1][:top_k]

    return [
        (chunks[i], float(scores[i]))
        for i in indices
    ]

# ---------------- Reranker ----------------

print("Loading CrossEncoder reranker...")
reranker = CrossEncoder(RERANKER_MODEL)
print("Reranker loaded.")

def rerank_candidates(question, candidates):
    if not candidates:
        return []

    pairs = [
        (question, chunk["text"])
        for chunk, score in candidates
    ]

    scores = reranker.predict(pairs)
    indices = np.argsort(scores)[::-1]

    return [candidates[i] for i in indices]

# ---------------- Ground-truth ranking ----------------

def target_rank(target_id, ranked_chunks):
    target_pattern = re.compile(
        rf"\bIDV{target_id}\b",
        flags=re.IGNORECASE
    )

    for rank, (chunk, score) in enumerate(
        ranked_chunks, start=1
    ):
        if target_pattern.search(chunk["text"]):
            return rank

    return None

def recall_at_k(ranks, k):
    if not ranks:
        return 0.0

    return sum(
        rank is not None and rank <= k
        for rank in ranks
    ) / len(ranks)

def mean_reciprocal_rank(ranks):
    if not ranks:
        return 0.0

    return sum(
        1.0 / rank if rank is not None else 0.0
        for rank in ranks
    ) / len(ranks)

# ---------------- Evaluation ----------------

rows = []

for target_id, question in tests:
    print(f"Evaluating target IDV{target_id}...")

    # Retrieve once; both methods use the same candidate pool.
    candidates = retrieve(question, top_k=TOP_K)

    embedding_rank = target_rank(target_id, candidates)

    reranked = rerank_candidates(question, candidates)
    reranker_rank = target_rank(target_id, reranked)

    rows.append({
        "target_id": f"IDV{target_id}",
        "question": question,
        "embedding_rank": (
            embedding_rank if embedding_rank is not None else ""
        ),
        "reranker_rank": (
            reranker_rank if reranker_rank is not None else ""
        ),
        "target_in_top10": int(embedding_rank is not None),
        "embedding_top1_source": (
            candidates[0][0]["source"] if candidates else ""
        ),
        "reranker_top1_source": (
            reranked[0][0]["source"] if reranked else ""
        ),
        "embedding_top1_text": (
            candidates[0][0]["text"] if candidates else ""
        ),
        "reranker_top1_text": (
            reranked[0][0]["text"] if reranked else ""
        ),
    })

    print(
        f"  Embedding rank: {embedding_rank}; "
        f"Reranker rank: {reranker_rank}"
    )

# ---------------- Save CSV ----------------

with OUTPUT_CSV.open(
    "w", newline="", encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

embedding_ranks = [
    row["embedding_rank"] or None for row in rows
]
reranker_ranks = [
    row["reranker_rank"] or None for row in rows
]

print("\n" + "=" * 55)
print("SEMANTIC RETRIEVAL EVALUATION")
print("=" * 55)
print("Number of questions:", len(rows))

for label, ranks in [
    ("Embedding-only", embedding_ranks),
    ("CrossEncoder reranking", reranker_ranks),
]:
    print(f"\n{label}")
    print(f"Recall@1:  {recall_at_k(ranks, 1):.2%}")
    print(f"Recall@3:  {recall_at_k(ranks, 3):.2%}")
    print(f"Recall@10: {recall_at_k(ranks, 10):.2%}")
    print(f"MRR:       {mean_reciprocal_rank(ranks):.4f}")

print("\nResults saved to:", OUTPUT_CSV)
