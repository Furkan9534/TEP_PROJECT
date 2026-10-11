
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
OUTPUT_CSV = PROJECT_DIR / "hard_semantic_retrieval_results.csv"

TOP_K = 10

# ---------------- Hard test set ----------------
# Ground-truth labels are separate from the questions.
# Questions do not contain IDV identifiers.

tests = [
    ("H01", "Which abrupt disturbance changes the A-to-C ratio while the B fraction is held steady?", 1),
    ("H02", "In Stream 4, which step event alters B content without changing the A/C proportion?", 2),
    ("H03", "Which sudden event changes the temperature of the D stream entering through Stream 2?", 3),
    ("H04", "Which abrupt temperature disturbance occurs at the reactor cooling-water inlet?", 4),
    ("H05", "Which sudden temperature disturbance occurs at the condenser cooling-water inlet?", 5),
    ("H06", "Which step event corresponds to a loss of the A feed supplied through Stream 1?", 6),
    ("H07", "Which step fault concerns a pressure loss in the C header associated with Stream 4?", 7),
    ("H08", "Which randomly varying disturbance changes the mixture proportions of A, B and C in Stream 4?", 8),
    ("H09", "Which fault randomly varies the temperature of the D feed entering through Stream 2?", 9),
    ("H10", "Which random temperature variation affects the C feed in Stream 4?", 10),
    ("H11", "The reactor coolant inlet temperature varies randomly rather than changing in a single step. Which entry matches?", 11),
    ("H12", "The condenser coolant inlet temperature fluctuates randomly. Which entry describes this rather than a step change?", 12),
    ("H13", "Which entry represents reaction kinetics changing gradually over time instead of abruptly?", 13),
    ("H14", "Which entry lists a sticking fault affecting the reactor cooling-water valve?", 14),
    ("H15", "Which entry lists a sticking fault affecting the condenser cooling-water valve?", 15),

    # Confusable pairs: same variable, different fault type
    ("H16", "Which step disturbance affects reactor coolant inlet temperature, rather than random variation?", 4),
    ("H17", "Which random disturbance affects condenser coolant inlet temperature, rather than a step change?", 12),
    ("H18", "Which random fault affects D-feed temperature, rather than a step disturbance in that stream?", 9),
    ("H19", "Which step fault affects condenser coolant inlet temperature, not the reactor coolant inlet?", 5),

    # Confusable equipment / variables
    ("H20", "Which valve-related entry concerns the reactor cooling-water system rather than the condenser system?", 14),
    ("H21", "Which event changes the A/C feed ratio while leaving B composition unchanged, rather than changing B composition itself?", 1),
    ("H22", "Which event changes B composition while the A/C ratio stays fixed, rather than changing the A/C ratio itself?", 2),
    ("H23", "Which random disturbance changes the composition of the A, B and C feed mixture, rather than a feed temperature?", 8),
]

# ---------------- Load knowledge base ----------------

chunks = []

for file_path in sorted(KB_DIR.glob("*.txt")):
    content = file_path.read_text(encoding="utf-8")

    for paragraph in re.split(r"\n\s*\n", content):
        paragraph = paragraph.strip()

        if paragraph:
            chunks.append({
                "text": paragraph,
                "source": file_path.name
            })

if not chunks:
    raise RuntimeError(f"No text documents found in {KB_DIR}")

print("Knowledge-base chunks:", len(chunks))

# ---------------- Ollama embeddings ----------------

def get_embeddings(texts):
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts
        },
        timeout=180
    )
    response.raise_for_status()

    data = response.json()

    if "embeddings" not in data:
        raise RuntimeError(
            f"Unexpected Ollama response: {data}"
        )

    return data["embeddings"]


print("Creating knowledge-base embeddings...")

vectors = np.asarray(
    get_embeddings([chunk["text"] for chunk in chunks]),
    dtype=np.float32
)

vectors /= np.maximum(
    np.linalg.norm(vectors, axis=1, keepdims=True),
    1e-12
)

# ---------------- Embedding retrieval ----------------

def retrieve(question, top_k=TOP_K):
    query_vector = np.asarray(
        get_embeddings([question])[0],
        dtype=np.float32
    )

    query_vector /= max(
        float(np.linalg.norm(query_vector)),
        1e-12
    )

    similarities = vectors @ query_vector
    indices = np.argsort(similarities)[::-1][:top_k]

    return [
        (chunks[i], float(similarities[i]))
        for i in indices
    ]

# ---------------- CrossEncoder reranking ----------------

print("Loading CrossEncoder reranker...")

reranker = CrossEncoder(RERANKER_MODEL)

print("Reranker loaded.")


def rerank_candidates(question, candidates):
    if not candidates:
        return []

    pairs = [
        (question, chunk["text"])
        for chunk, _ in candidates
    ]

    scores = np.asarray(
        reranker.predict(pairs),
        dtype=np.float32
    )

    indices = np.argsort(scores)[::-1]

    return [
        (candidates[i][0], float(scores[i]))
        for i in indices
    ]

# ---------------- Ground-truth ranking ----------------

def target_rank(target_id, ranked_chunks):
    pattern = re.compile(
        rf"\bIDV{target_id}\b",
        flags=re.IGNORECASE
    )

    for rank, (chunk, score) in enumerate(
        ranked_chunks,
        start=1
    ):
        if pattern.search(chunk["text"]):
            return rank

    return None


def recall_at_k(ranks, k):
    if not ranks:
        return 0.0

    hits = sum(
        rank is not None and rank <= k
        for rank in ranks
    )

    return hits / len(ranks)


def mean_reciprocal_rank(ranks):
    if not ranks:
        return 0.0

    reciprocal_ranks = [
        1.0 / rank if rank is not None else 0.0
        for rank in ranks
    ]

    return sum(reciprocal_ranks) / len(reciprocal_ranks)

# ---------------- Evaluation ----------------

rows = []

for test_id, question, target_id in tests:
    print(f"Evaluating {test_id} -> IDV{target_id}")

    # Both methods use exactly the same candidate pool.
    candidates = retrieve(question, top_k=TOP_K)

    embedding_rank = target_rank(
        target_id,
        candidates
    )

    reranked = rerank_candidates(
        question,
        candidates
    )

    reranker_rank = target_rank(
        target_id,
        reranked
    )

    rows.append({
        "test_id": test_id,
        "question": question,
        "target_id": f"IDV{target_id}",

        "embedding_rank": (
            embedding_rank
            if embedding_rank is not None
            else ""
        ),

        "reranker_rank": (
            reranker_rank
            if reranker_rank is not None
            else ""
        ),

        "target_in_embedding_top10": int(
            embedding_rank is not None
        ),

        "embedding_top1_source": (
            candidates[0][0]["source"]
            if candidates else ""
        ),

        "reranker_top1_source": (
            reranked[0][0]["source"]
            if reranked else ""
        ),

        "embedding_top1_text": (
            candidates[0][0]["text"]
            if candidates else ""
        ),

        "reranker_top1_text": (
            reranked[0][0]["text"]
            if reranked else ""
        ),
    })

    print(
        f"  Embedding rank: {embedding_rank}; "
        f"Reranker rank: {reranker_rank}"
    )

# ---------------- Save CSV ----------------

if rows:
    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

# ---------------- Metrics ----------------

embedding_ranks = [
    row["embedding_rank"] or None
    for row in rows
]

reranker_ranks = [
    row["reranker_rank"] or None
    for row in rows
]

print("\n" + "=" * 55)
print("HARD SEMANTIC RETRIEVAL EVALUATION")
print("=" * 55)

print("Number of questions:", len(rows))
print("Candidate pool size:", TOP_K)

for label, ranks in [
    ("Embedding-only", embedding_ranks),
    ("CrossEncoder reranking", reranker_ranks),
]:
    print(f"\n{label}")
    print(f"Recall@1:  {recall_at_k(ranks, 1):.2%}")
    print(f"Recall@3:  {recall_at_k(ranks, 3):.2%}")
    print(f"Recall@10: {recall_at_k(ranks, 10):.2%}")
    print(f"MRR:       {mean_reciprocal_rank(ranks):.4f}")

embedding_hits = sum(
    rank is not None
    for rank in embedding_ranks
)

reranker_hits = sum(
    rank is not None
    for rank in reranker_ranks
)

print("\nTarget retrieved in embedding top 10:")
print(f"{embedding_hits}/{len(rows)}")

print("Target present after reranking:")
print(f"{reranker_hits}/{len(rows)}")

print("\nResults saved to:", OUTPUT_CSV)
