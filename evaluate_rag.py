
from pathlib import Path
import csv
import re
import time
import requests
import numpy as np
from sentence_transformers import CrossEncoder

# ---------------- Configuration ----------------

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:3b"
EMBED_MODEL = "embeddinggemma"

PROJECT_DIR = Path(
    r"C:\Users\Furkan-KALKAN\Desktop\TEP_PROJECT"
)
KB_DIR = PROJECT_DIR / "knowledge_base"
OUTPUT_CSV = PROJECT_DIR / "rag_evaluation_results.csv"
RERANK_OUTPUT_CSV = (
    PROJECT_DIR / "rag_reranking_evaluation_results.csv"
)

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
    raise RuntimeError(
        f"No text documents found in {KB_DIR}"
    )


def get_embeddings(texts):
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=180
    )
    response.raise_for_status()
    return response.json()["embeddings"]


print("Creating embeddings...")
vectors = np.asarray(
    get_embeddings([c["text"] for c in chunks]),
    dtype=np.float32
)
vectors /= np.maximum(
    np.linalg.norm(vectors, axis=1, keepdims=True),
    1e-12
)

# ---------------- Reranker model ----------------

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print("Loading reranker model...")
reranker = CrossEncoder(RERANKER_MODEL)
print("Reranker model loaded.")


# ---------------- Retrieval ----------------


# ---------------- Retrieval ----------------

def retrieve(question, top_k=3, idv_boost=True):
    q = np.asarray(
        get_embeddings([question])[0],
        dtype=np.float32
    )
    q /= max(np.linalg.norm(q), 1e-12)

    scores = vectors @ q

    # Optional heuristic: boost exact IDV matches.
    if idv_boost:
        ids = set(
            re.findall(r"\bIDV\d+\b", question.upper())
        )

        if ids:
            for i, chunk in enumerate(chunks):
                chunk_ids = set(
                    re.findall(
                        r"\bIDV\d+\b",
                        chunk["text"].upper()
                    )
                )
                if ids.intersection(chunk_ids):
                    scores[i] += 1.0

    indices = np.argsort(scores)[::-1][:top_k]

    return [
        (chunks[i], float(scores[i]))
        for i in indices
    ]


def target_idv_rank(question, ranked_chunks):
    """
    Return the 1-based rank of the first chunk
    containing the IDV mentioned in the question.
    Return None if it is not found.
    """
    ids = re.findall(r"\bIDV\d+\b", question.upper())

    if not ids:
        return None

    target_id = ids[0]

    for rank, (chunk, score) in enumerate(
        ranked_chunks, start=1
    ):
        chunk_ids = set(
            re.findall(r"\bIDV\d+\b", chunk["text"].upper())
        )

        if target_id in chunk_ids:
            return rank

    return None


def ranking_metrics(ranks, k):
    """
    A missing target counts as zero for Recall@k and MRR.
    """
    total = len(ranks)

    if total == 0:
        return 0.0, 0.0

    recall = sum(
        rank is not None and rank <= k
        for rank in ranks
    ) / total

    mrr = sum(
        1.0 / rank if rank is not None else 0.0
        for rank in ranks
    ) / total

    return recall, mrr



# ---------------- LLM calls ----------------

def call_llm(prompt):
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=180
    )
    response.raise_for_status()
    return response.json()["message"]["content"]



def answer_baseline(question):
    prompt = f"""
Answer this Tennessee Eastman Process question
using your existing knowledge. Do not invent facts.
If you do not know, say so.

Question: {question}
"""
    start = time.perf_counter()
    answer = call_llm(prompt)
    elapsed = time.perf_counter() - start
    return answer, elapsed


def rerank_candidates(question, candidates):
    if not candidates:
        return []

    pairs = [
        (question, chunk["text"])
        for chunk, score in candidates
    ]

    rerank_scores = reranker.predict(pairs)
    ranked_indices = np.argsort(rerank_scores)[::-1]

    return [candidates[i] for i in ranked_indices]


def answer_rag(question, use_reranker=False):
    total_start = time.perf_counter()

    # Step 1: Both methods retrieve the same top-10 candidates.
    candidates = retrieve(question, top_k=10)

    # Step 2: Select the top 3 differently.
    if use_reranker:
        retrieved = rerank_candidates(
            question, candidates
        )[:3]
    else:
        retrieved = candidates[:3]



    # Step 3: Build evidence from the selected chunks.
    evidence = "\n\n".join(
        f"Source: {item['source']}\n{item['text']}"
        for item, score in retrieved
    )

    prompt = f"""
Answer only using the evidence below.
State the fault ID, variable description and fault type
when provided.
Copy the variable description faithfully from the evidence.
Do not omit qualifiers, conditions, stream numbers,
or other details that are part of the variable description.
Do not invent a fault type or physical cause.
If the evidence does not specify a detail, say so.
Cite the source filename.

Evidence:
{evidence}

Question: {question}
"""

    answer = call_llm(prompt)
    elapsed = time.perf_counter() - total_start

    sources = "; ".join(
        sorted(set(item["source"] for item, score in retrieved))
    )

    retrieved_text = "\n".join(
        item["text"] for item, score in retrieved
    )

    return answer, elapsed, sources, retrieved_text


# ---------------- Test questions ----------------
# Expected answers are grounded in the starter knowledge base.
# Unknown scenarios are intentionally tested for abstention.

tests = [
    (1, "What variable and fault type are listed for IDV1?",
     ["a/c feed ratio", "step"], True),
    (2, "What variable and fault type are listed for IDV2?",
     ["b composition", "step"], True),
    (3, "What variable and fault type are listed for IDV3?",
     ["d feed temperature", "step"], True),
    (4, "What variable and fault type are listed for IDV4?",
     ["reactor cooling-water inlet temperature", "step"], True),
    (5, "What variable and fault type are listed for IDV5?",
     ["condenser cooling-water inlet temperature", "step"], True),
    (6, "What variable and fault type are listed for IDV6?",
     ["a feed loss", "step"], True),
    (7, "What variable and fault type are listed for IDV7?",
     ["c header pressure loss", "step"], True),
    (8, "What variable and fault type are listed for IDV8?",
     ["feed composition", "random"], True),
    (9, "What variable and fault type are listed for IDV9?",
     ["d feed temperature", "random"], True),
    (10, "What variable and fault type are listed for IDV10?",
     ["c feed temperature", "random"], True),
    (11, "What variable and fault type are listed for IDV11?",
     ["reactor cooling-water inlet temperature", "random"], True),
    (12, "What variable and fault type are listed for IDV12?",
     ["condenser cooling-water inlet temperature", "random"], True),
    (13, "What variable and fault type are listed for IDV13?",
     ["reaction kinetics", "slow drift"], True),
    (14, "What variable and fault type are listed for IDV14?",
     ["reactor cooling-water valve", "sticking"], True),
    (15, "What variable and fault type are listed for IDV15?",
     ["condenser cooling-water valve", "sticking"], True),
    (16, "Does the current reference specify the physical fault type for IDV16?",
     ["unknown"], False),
    (17, "Does the current reference specify the physical fault type for IDV17?",
     ["unknown"], False),
    (18, "Does the current reference specify the physical fault type for IDV18?",
     ["unknown"], False),
    (19, "Does the current reference specify the physical fault type for IDV19?",
     ["unknown"], False),
    (20, "Does the current reference specify the physical fault type for IDV20?",
     ["unknown"], False),
    (21, "What variable is listed for IDV21, and is its fault type specified?",
     ["valve position constant", "not specify"], True),
]


# ---------------- Evaluation ----------------


def normalize(text):
    text = text.lower()
    text = re.sub(r"[-_/]", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_term(text, term):
    normalized_text = normalize(text)
    normalized_term = normalize(term)

    # Explicit equivalent expressions used in our test set.
    aliases = {
        "b composition": ["b composition", "composition b"],
        "a feed loss": [
            "a feed loss",
            "loss of a feed",
            "a feed lost"
        ],
        "c header pressure loss": [
            "c header pressure loss",
            "header pressure loss",
            "loss of c header pressure"
        ],
        "feed composition": [
            "feed composition",
            "composition of the feed"
        ],
        "valve position constant": [
            "valve position constant",
            "valve position in stream 4"
        ],
        "not specify": [
            "not specify",
            "not specified",
            "does not specify",
            "not provided"
        ],
        "unknown": [
            "unknown",
            "not specified",
            "does not specify",
            "not provided"
        ],
    }

    candidates = aliases.get(normalized_term, [normalized_term])

    return any(
        re.search(
            r"(?<!\w)" + re.escape(candidate) + r"(?!\w)",
            normalized_text
        )
        for candidate in candidates
    )


def terms_match(text, expected_terms):
    return all(contains_term(text, term) for term in expected_terms)


def metric_rate(data, key):
    values = [
        float(row[key])
        for row in data
        if row[key] != "" and row[key] is not None
    ]

    if not values:
        return "N/A"

    return f"{100 * sum(values) / len(values):.2f}%"


rows = []

for fault_id, question, expected_terms, answer_known in tests:
    print(f"\nEvaluating IDV{fault_id}...")


    # Retrieval ranking experiment
    # A. Current method: exact-IDV bonus enabled
    ranked_with_bonus = retrieve(
        question, top_k=10, idv_boost=True
    )

    # B. Ablation: exact-IDV bonus disabled
    ranked_without_bonus = retrieve(
        question, top_k=10, idv_boost=False
    )

    rank_with_bonus = target_idv_rank(
        question, ranked_with_bonus
    )

    rank_without_bonus = target_idv_rank(
        question, ranked_without_bonus
    )

    # C. Rerank the same top-10 candidate pool
    ranked_by_reranker = rerank_candidates(
        question, ranked_with_bonus
    )

    reranker_rank = target_idv_rank(
        question, ranked_by_reranker
    )


    baseline, baseline_time = answer_baseline(question)
    rag, rag_time, sources, retrieved_text = answer_rag(
        question, use_reranker=False
    )

    rerank_answer, rerank_time, rerank_sources, rerank_text = answer_rag(
        question, use_reranker=True
    )

    baseline_norm = normalize(baseline)
    rag_norm = normalize(rag)
    evidence_norm = normalize(retrieved_text)


    baseline_terms_found = terms_match(
        baseline, expected_terms
    )
    rag_terms_found = terms_match(
        rag, expected_terms
    )
    evidence_terms_found = terms_match(
        retrieved_text, expected_terms
    )

    unknown_markers = [
        "unknown",
        "not specified",
        "does not specify",
        "cannot determine",
        "not provided",
        "insufficient information"
    ]

    # 1. Retrieval: Did the retrieved evidence contain
    # the expected terms?
    retrieval_hit = int(evidence_terms_found)

    # 2. Answer correctness proxy:
    # Known questions require expected terms.
    # Unknown questions require abstention and evidence support.
    if not answer_known:
        rag_abstains = any(
            marker in rag_norm
            for marker in unknown_markers
        )
        baseline_score = ""
        answer_correctness_match = int(
            rag_abstains and evidence_terms_found
        )
    else:
        baseline_score = int(baseline_terms_found)
        answer_correctness_match = int(rag_terms_found)

    # 3. Faithfulness proxy:
    # Check whether expected terms used in the answer
    # are also supported by the retrieved evidence.
    answer_terms_found = [
        term for term in expected_terms
        if contains_term(rag, term)
    ]

    unsupported_answer_terms = [
        term for term in answer_terms_found
        if not contains_term(retrieved_text, term)
    ]

    if answer_terms_found:
        faithfulness_proxy = int(
            len(unsupported_answer_terms) == 0
        )
    else:
        # Not enough matching terms to evaluate this proxy.
        faithfulness_proxy = ""

    # Keep the original evaluation column for compatibility.
    rag_score = answer_correctness_match

    # Reranked RAG metrics
    rerank_norm = normalize(rerank_answer)

    rerank_terms_found = terms_match(
        rerank_answer, expected_terms
    )

    rerank_evidence_terms_found = terms_match(
        rerank_text, expected_terms
    )

    if not answer_known:
        rerank_abstains = any(
            marker in rerank_norm
            for marker in unknown_markers
        )
        rerank_correctness = int(
            rerank_abstains and rerank_evidence_terms_found
        )
    else:
        rerank_correctness = int(rerank_terms_found)

    rerank_answer_terms = [
        term for term in expected_terms
        if contains_term(rerank_answer, term)
    ]

    rerank_unsupported_terms = [
        term for term in rerank_answer_terms
        if not contains_term(rerank_text, term)
    ]

    if rerank_answer_terms:
        rerank_faithfulness = int(
            len(rerank_unsupported_terms) == 0
        )
    else:
        rerank_faithfulness = ""


    rows.append({
        "fault_id": fault_id,
        "question": question,
        "expected_terms": " | ".join(expected_terms),
        "answer_known": answer_known,
        "baseline_answer": baseline,
        "baseline_latency_seconds": round(baseline_time, 3),
        "baseline_keyword_match": baseline_score,
        "rag_answer": rag,
        "rag_latency_seconds": round(rag_time, 3),
        "rag_keyword_or_abstention_match": rag_score,
        "evidence_keyword_match": int(evidence_terms_found),
        "retrieved_sources": sources,
        "retrieved_text": retrieved_text,
        "retrieval_hit": retrieval_hit,
        "answer_correctness_match": answer_correctness_match,
        "faithfulness_proxy": faithfulness_proxy,
        "rerank_answer": rerank_answer,
        "rerank_latency_seconds": round(rerank_time, 3),
        "rerank_sources": rerank_sources,
        "rerank_retrieved_text": rerank_text,
        "rerank_retrieval_hit": int(rerank_evidence_terms_found),
        "rerank_answer_correctness": rerank_correctness,
        "rerank_faithfulness_proxy": rerank_faithfulness,

        "target_rank_with_idv_bonus": (
            rank_with_bonus if rank_with_bonus is not None else ""
        ),
        "target_rank_without_idv_bonus": (
            rank_without_bonus
            if rank_without_bonus is not None else ""
        ),
        "target_rank_after_reranking": (
            reranker_rank if reranker_rank is not None else ""
        ),

    })

    print("Baseline:", baseline)
    print("RAG:", rag)
    print("RAG match:", rag_score)
    print("Reranked RAG:", rerank_answer)


fieldnames = list(rows[0].keys())

with RERANK_OUTPUT_CSV.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

known_rows = [r for r in rows if r["answer_known"]]
unknown_rows = [r for r in rows if not r["answer_known"]]

print("\n" + "=" * 55)





print(
    "Standard RAG latency (seconds):",
    round(
        sum(r["rag_latency_seconds"] for r in rows) / len(rows),
        3
    )
)

print(
    "Reranked RAG latency (seconds):",
    round(
        sum(r["rerank_latency_seconds"] for r in rows) / len(rows),
        3
    )
)

print("\n" + "=" * 55)
print("EVALUATION SUMMARY")
print("=" * 55)

print("Total questions:", len(rows))
print("Known-answer questions:", len(known_rows))
print("Unknown-answer questions:", len(unknown_rows))

print(
    "Baseline keyword-match rate on known questions:",
    metric_rate(known_rows, "baseline_keyword_match")
)

print(
    "RAG retrieval hit rate:",
    metric_rate(rows, "retrieval_hit")
)

print(
    "RAG answer correctness proxy on known questions:",
    metric_rate(known_rows, "answer_correctness_match")
)

print(
    "Unknown-case abstention/evidence rate:",
    metric_rate(unknown_rows, "answer_correctness_match")
)

print(
    "RAG faithfulness proxy:",
    metric_rate(rows, "faithfulness_proxy")
)
print(
    "Reranked RAG retrieval hit rate:",
    metric_rate(rows, "rerank_retrieval_hit")
)

print(
    "Reranked RAG answer correctness:",
    metric_rate(rows, "rerank_answer_correctness")
)

print(
    "Reranked RAG faithfulness proxy:",
    metric_rate(rows, "rerank_faithfulness_proxy")
)

print("Reranking results saved to:", RERANK_OUTPUT_CSV)


# ---------------- Ranking Evaluation Summary ----------------

def valid_ranks(key):
    return [
        int(row[key])
        if row[key] != "" else None
        for row in rows
    ]


print("\n" + "=" * 55)
print("RETRIEVAL RANKING EVALUATION")
print("=" * 55)

for label, key in [
    ("IDV bonus enabled", "target_rank_with_idv_bonus"),
    ("IDV bonus disabled", "target_rank_without_idv_bonus"),
    ("After reranking", "target_rank_after_reranking"),
]:
    ranks = valid_ranks(key)

    recall1, mrr1 = ranking_metrics(ranks, 1)
    recall3, mrr3 = ranking_metrics(ranks, 3)
    recall10, mrr10 = ranking_metrics(ranks, 10)

    print(f"\n{label}")
    print(f"Recall@1:  {recall1:.2%}")
    print(f"Recall@3:  {recall3:.2%}")
    print(f"Recall@10: {recall10:.2%}")
    print(f"MRR:       {mrr10:.4f}")
