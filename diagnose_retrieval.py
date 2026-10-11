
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
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

PROJECT_DIR = Path(
    r"C:\Users\Furkan-KALKAN\Desktop\TEP_PROJECT"
)
KB_DIR = PROJECT_DIR / "knowledge_base"

SUMMARY_CSV = PROJECT_DIR / "retrieval_diagnostic_summary.csv"
CANDIDATES_CSV = PROJECT_DIR / "retrieval_candidate_rankings.csv"

TOP_K = 10
FINAL_K = 3

TEST_CASES = [
    {
        "question": "Which disturbance changes the A/C feed ratio while B composition remains constant?",
        "ids": {1},
    },
    {
        "question": "Which fault changes the B composition while the A/C ratio remains constant?",
        "ids": {2},
    },
    {
        "question": "Which disturbance changes the D feed temperature in Stream 2?",
        "ids": {3, 9},
    },
    {
        "question": "What fault involves the reactor cooling-water inlet temperature?",
        "ids": {4, 11},
    },
    {
        "question": "What fault involves the condenser cooling-water inlet temperature?",
        "ids": {5, 12},
    },
    {
        "question": "Which disturbance involves a loss of A feed in Stream 1?",
        "ids": {6},
    },
    {
        "question": "Which fault involves a loss of C header pressure in Stream 4?",
        "ids": {7},
    },
    {
        "question": "Which disturbance randomly changes the A, B and C feed composition?",
        "ids": {8},
    },
    {
        "question": "Which disturbance randomly changes the D feed temperature?",
        "ids": {9},
    },
    {
        "question": "Which disturbance randomly changes the C feed temperature?",
        "ids": {10},
    },
    {
        "question": "Which disturbance randomly changes the reactor cooling-water inlet temperature?",
        "ids": {11},
    },
    {
        "question": "Which disturbance randomly changes the condenser cooling-water inlet temperature?",
        "ids": {12},
    },
    {
        "question": "Which fault involves a slow drift in reaction kinetics?",
        "ids": {13},
    },
    {
        "question": "Which fault involves sticking of the reactor cooling-water valve?",
        "ids": {14},
    },
    {
        "question": "Which fault involves sticking of the condenser cooling-water valve?",
        "ids": {15},
    },
]


# ---------------- Ollama ----------------

def ollama_generate(prompt):
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def ollama_embed(texts):
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts,
        },
        timeout=180,
    )
    response.raise_for_status()
    return np.asarray(
        response.json()["embeddings"],
        dtype=np.float32,
    )


def cosine_scores(query_embedding, document_embeddings):
    q = query_embedding / (
        np.linalg.norm(query_embedding) + 1e-12
    )
    d = document_embeddings / (
        np.linalg.norm(
            document_embeddings, axis=1, keepdims=True
        ) + 1e-12
    )
    return d @ q


# ---------------- Knowledge base ----------------

def load_chunks():
    chunks = []

    for path in sorted(KB_DIR.glob("*.txt")):
        content = path.read_text(encoding="utf-8")

        for chunk in re.split(r"\n\s*\n", content.strip()):
            chunk = chunk.strip()
            if chunk:
                chunks.append({
                    "source": path.name,
                    "text": chunk,
                })

    if not chunks:
        raise RuntimeError(f"No text chunks found in {KB_DIR}")

    return chunks


def extract_ids(text):
    matches = re.findall(
        r"\bIDV\s*[-:]?\s*(\d+)\b",
        text,
        flags=re.IGNORECASE,
    )
    return {int(value) for value in matches}


def format_ids(ids):
    if not ids:
        return ""
    return ",".join(f"IDV{i}" for i in sorted(ids))


def build_context(indices, chunks):
    return "\n\n".join(
        f"[Source: {chunks[int(i)]['source']}]\n"
        f"{chunks[int(i)]['text']}"
        for i in indices
    )


# ---------------- Answer generation ----------------


def generate_answer(question, context):
    prompt = f"""
You are a careful technical assistant answering questions about
Tennessee Eastman Process (TEP) disturbances.

Use ONLY the evidence provided below.

STRICT RULES:
1. Identify every IDV that directly matches the question.
2. For each IDV, verify its number against the description in the evidence.
3. Never assign a description to an IDV unless that description
   appears in the same source entry.
4. Pay close attention to similar variables that distinguish
   different disturbances.
5. If the evidence contains multiple disturbances involving the
   same variable, include all that match the question.
6. Distinguish step changes, random changes, slow drift, and
   sticking faults when the evidence specifies the type.
7. Never invent a fault type or technical detail.
8. If the evidence is insufficient, explicitly say so.
9. Do not choose an IDV merely because its description sounds similar.
10. Check that every IDV number agrees with its own description
    before submitting your answer.

OUTPUT FORMAT:
For each matching disturbance, use one separate bullet:

- IDV: IDV<number>
  Variable: <variable described in the evidence>
  Fault type: <type from evidence, or "Not specified">
  Evidence: <short phrase supported by the evidence>

If no disturbance can be identified from the evidence, explain
what information is missing.

EVIDENCE:
{context}

QUESTION:
{question}

VERIFICATION:
Before answering, verify that each IDV number matches its variable
and fault type in the evidence.

ANSWER:
"""
    return ollama_generate(prompt)



# ---------------- Evaluation helpers ----------------

def coverage(expected_ids, found_ids):
    if not expected_ids:
        return 1.0
    return len(expected_ids & found_ids) / len(expected_ids)


def diagnose(expected_ids, top10_ids, context_ids, answer_ids):
    top10_coverage = coverage(expected_ids, top10_ids)
    context_coverage = coverage(expected_ids, context_ids)
    answer_coverage = coverage(expected_ids, answer_ids)

    if top10_coverage < 1.0:
        diagnosis = "RETRIEVAL_TOP10_MISS"
    elif context_coverage < 1.0:
        diagnosis = "RANKING_OR_CONTEXT_SELECTION_LIMITATION"
    elif answer_coverage < 1.0:
        diagnosis = "POSSIBLE_GENERATION_ERROR"
    else:
        diagnosis = "EXPECTED_IDS_PRESENT"

    return {
        "top10_expected_id_coverage": round(top10_coverage, 3),
        "context_expected_id_coverage": round(context_coverage, 3),
        "answer_expected_id_coverage": round(answer_coverage, 3),
        "exact_answer_id_match": int(answer_ids == expected_ids),
        "unexpected_answer_ids": format_ids(answer_ids - expected_ids),
        "diagnosis": diagnosis,
    }


# ---------------- Main ----------------

def main():
    print("Loading knowledge base...")
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks.")

    print("Embedding knowledge base...")
    doc_embeddings = ollama_embed(
        [chunk["text"] for chunk in chunks]
    )

    if len(doc_embeddings) != len(chunks):
        raise RuntimeError("Embedding count does not match chunk count.")

    print("Loading CrossEncoder...")
    reranker = CrossEncoder(RERANK_MODEL)

    summary_rows = []
    candidate_rows = []

    for q_num, test in enumerate(TEST_CASES, start=1):
        question = test["question"]
        expected_ids = test["ids"]

        print(f"\nQ{q_num}/{len(TEST_CASES)}: {question}")

        q_embedding = ollama_embed([question])[0]
        similarities = cosine_scores(q_embedding, doc_embeddings)

        # Stage 1: dense retrieval
        candidate_indices = np.argsort(similarities)[::-1][:TOP_K]

        # Stage 2: rerank only the retrieved candidates
        pairs = [
            (question, chunks[int(i)]["text"])
            for i in candidate_indices
        ]
        rerank_scores = np.asarray(reranker.predict(pairs)).reshape(-1)
        rerank_order = np.argsort(rerank_scores)[::-1]
        reranked_indices = candidate_indices[rerank_order]

        embedding_rank = {
            int(idx): rank
            for rank, idx in enumerate(candidate_indices, start=1)
        }
        rerank_rank = {
            int(candidate_indices[pos]): rank
            for rank, pos in enumerate(rerank_order, start=1)
        }
        rerank_score_by_index = {
            int(candidate_indices[pos]): float(rerank_scores[pos])
            for pos in range(len(candidate_indices))
        }

        # Save all top-K candidates with both ranks.
        for idx in candidate_indices:
            idx = int(idx)
            chunk = chunks[idx]
            candidate_ids = extract_ids(chunk["text"])

            candidate_rows.append({
                "question_id": q_num,
                "question": question,
                "expected_ids": format_ids(expected_ids),
                "embedding_rank": embedding_rank[idx],
                "embedding_similarity": round(
                    float(similarities[idx]), 6
                ),
                "crossencoder_rank": rerank_rank[idx],
                "crossencoder_score": round(
                    rerank_score_by_index[idx], 6
                ),
                "in_embedding_top3": int(embedding_rank[idx] <= FINAL_K),
                "in_reranked_top3": int(rerank_rank[idx] <= FINAL_K),
                "candidate_ids": format_ids(candidate_ids),
                "contains_expected_id": int(
                    bool(candidate_ids & expected_ids)
                ),
                "source": chunk["source"],
                "chunk_text": chunk["text"],
            })

        top10_ids = set()
        for idx in candidate_indices:
            top10_ids |= extract_ids(chunks[int(idx)]["text"])

        methods = {
            "standard_rag": candidate_indices[:FINAL_K],
            "reranked_rag": reranked_indices[:FINAL_K],
        }

        for method, selected_indices in methods.items():
            context = build_context(selected_indices, chunks)

            context_ids = set()
            for idx in selected_indices:
                context_ids |= extract_ids(chunks[int(idx)]["text"])

            start = time.time()
            answer = generate_answer(question, context)
            latency = time.time() - start

            answer_ids = extract_ids(answer)

            metrics = diagnose(
                expected_ids,
                top10_ids,
                context_ids,
                answer_ids,
            )

            row = {
                "question_id": q_num,
                "method": method,
                "question": question,
                "expected_ids": format_ids(expected_ids),
                "embedding_top10_ids": format_ids(top10_ids),
                "final_context_ids": format_ids(context_ids),
                "answer_ids": format_ids(answer_ids),
                **metrics,
                "answer_latency_seconds": round(latency, 3),
                "answer": answer,
                "context": context,
            }
            summary_rows.append(row)

            print(f"  Method: {method}")
            print(f"  Expected: {format_ids(expected_ids)}")
            print(f"  Top 10 IDs: {format_ids(top10_ids)}")
            print(f"  Context IDs: {format_ids(context_ids)}")
            print(f"  Answer IDs: {format_ids(answer_ids)}")
            print(f"  Diagnosis: {metrics['diagnosis']}")
            print(f"  Answer: {answer}")

    # Write diagnostic summary
    with SUMMARY_CSV.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(summary_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # Write candidate rankings
    with CANDIDATES_CSV.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(candidate_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(candidate_rows)

    print("\n" + "=" * 55)
    print("RETRIEVAL DIAGNOSTIC SUMMARY")
    print("=" * 55)

    for method in ("standard_rag", "reranked_rag"):
        rows = [
            row for row in summary_rows
            if row["method"] == method
        ]
        total = len(rows)

        exact = sum(row["exact_answer_id_match"] for row in rows)
        top10_full = sum(
            row["top10_expected_id_coverage"] == 1.0
            for row in rows
        )
        context_full = sum(
            row["context_expected_id_coverage"] == 1.0
            for row in rows
        )

        print(f"\n{method}")
        print(f"All expected IDs in top 10: {top10_full}/{total}")
        print(f"All expected IDs in final context: {context_full}/{total}")
        print(f"Exact answer ID match: {exact}/{total}")
        print(
            "Mean answer ID coverage: "
            f"{np.mean([r['answer_expected_id_coverage'] for r in rows]):.3f}"
        )

        for label in (
            "RETRIEVAL_TOP10_MISS",
            "RANKING_OR_CONTEXT_SELECTION_LIMITATION",
            "POSSIBLE_GENERATION_ERROR",
            "EXPECTED_IDS_PRESENT",
        ):
            count = sum(row["diagnosis"] == label for row in rows)
            print(f"{label}: {count}/{total}")

    print(f"\nSummary CSV: {SUMMARY_CSV}")
    print(f"Candidate CSV: {CANDIDATES_CSV}")


if __name__ == "__main__":
    main()
