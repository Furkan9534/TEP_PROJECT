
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

OUTPUT_CSV = PROJECT_DIR / "ground_truth_evaluation.csv"

TOP_K = 10
FINAL_K = 3

# Correct answers defined BEFORE evaluating the model.
# These labels must match the current project reference.

TEST_CASES = [
    {
        "question": "Which disturbance changes the A/C feed ratio while B composition remains constant?",
        "ids": {1},
        "types": {1: "step"},
    },
    {
        "question": "Which fault changes the B composition while the A/C ratio remains constant?",
        "ids": {2},
        "types": {2: "step"},
    },
    {
        "question": "Which disturbance changes the D feed temperature in Stream 2?",
        "ids": {3, 9},
        "types": {3: "step", 9: "random"},
    },
    {
        "question": "What fault involves the reactor cooling-water inlet temperature?",
        "ids": {4, 11},
        "types": {4: "step", 11: "random"},
    },
    {
        "question": "What fault involves the condenser cooling-water inlet temperature?",
        "ids": {5, 12},
        "types": {5: "step", 12: "random"},
    },
    {
        "question": "Which disturbance involves a loss of A feed in Stream 1?",
        "ids": {6},
        "types": {6: "step"},
    },
    {
        "question": "Which fault involves a loss of C header pressure in Stream 4?",
        "ids": {7},
        "types": {7: "step"},
    },
    {
        "question": "Which disturbance randomly changes the A, B and C feed composition?",
        "ids": {8},
        "types": {8: "random"},
    },
    {
        "question": "Which disturbance randomly changes the D feed temperature?",
        "ids": {9},
        "types": {9: "random"},
    },
    {
        "question": "Which disturbance randomly changes the C feed temperature?",
        "ids": {10},
        "types": {10: "random"},
    },
    {
        "question": "Which disturbance randomly changes the reactor cooling-water inlet temperature?",
        "ids": {11},
        "types": {11: "random"},
    },
    {
        "question": "Which disturbance randomly changes the condenser cooling-water inlet temperature?",
        "ids": {12},
        "types": {12: "random"},
    },
    {
        "question": "Which fault involves a slow drift in reaction kinetics?",
        "ids": {13},
        "types": {13: "slow drift"},
    },
    {
        "question": "Which fault involves sticking of the reactor cooling-water valve?",
        "ids": {14},
        "types": {14: "sticking"},
    },
    {
        "question": "Which fault involves sticking of the condenser cooling-water valve?",
        "ids": {15},
        "types": {15: "sticking"},
    },
]


# ---------------- Ollama helpers ----------------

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

    return np.array(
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
        text = path.read_text(encoding="utf-8")

        for chunk in re.split(r"\n\s*\n", text.strip()):
            chunk = chunk.strip()

            if chunk:
                chunks.append({
                    "source": path.name,
                    "text": chunk,
                })

    if not chunks:
        raise RuntimeError(
            f"No text chunks found in {KB_DIR}"
        )

    return chunks


def build_context(indices, chunks):
    selected = [chunks[int(i)] for i in indices]

    context = "\n\n".join(
        f"[Source: {item['source']}]\n{item['text']}"
        for item in selected
    )

    sources = ";".join(
        item["source"] for item in selected
    )

    return context, sources


# ---------------- Answer generation ----------------

def generate_answer(question, context):
    prompt = f"""
Answer the question using only the evidence below.

Rules:
- Identify the relevant IDV number or numbers.
- State the fault type for each identified IDV when available.
- If multiple IDVs match, include all relevant IDs.
- Do not assign a fault type to the wrong IDV.
- Do not invent facts.
- If the evidence is insufficient, say so.
- Keep the answer concise.

EVIDENCE:
{context}

QUESTION:
{question}

ANSWER:
"""
    return ollama_generate(prompt)


# ---------------- Ground-truth evaluation ----------------

def extract_idvs(answer):
    matches = re.findall(
        r"\bIDV\s*[-:]?\s*(\d+)\b",
        answer,
        flags=re.IGNORECASE,
    )

    return {int(value) for value in matches}


def normalize_text(text):
    text = text.lower().replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


def type_mentioned(answer, fault_type):
    text = normalize_text(answer)

    if fault_type == "slow drift":
        return bool(
            re.search(r"\bslow\s+drift\b", text)
        )

    if fault_type == "sticking":
        return bool(
            re.search(r"\bstick(?:ing)?\b", text)
        )

    if fault_type == "step":
        return bool(re.search(r"\bstep\b", text))

    if fault_type == "random":
        return bool(re.search(r"\brandom(?:ly)?\b", text))

    return False


def evaluate_answer(answer, test_case):
    expected_ids = test_case["ids"]
    expected_types = test_case["types"]

    predicted_ids = extract_idvs(answer)

    correct_ids = predicted_ids & expected_ids
    missing_ids = expected_ids - predicted_ids
    unexpected_ids = predicted_ids - expected_ids

    # Exact match requires every expected IDV and no extra IDVs.
    idv_exact_match = predicted_ids == expected_ids

    # This checks whether each expected type label appears
    # somewhere in the answer. It does NOT prove that the
    # type is correctly associated with its particular IDV.
    required_types = set(expected_types.values())

    covered_types = {
        fault_type
        for fault_type in required_types
        if type_mentioned(answer, fault_type)
    }

    type_label_coverage = (
        len(covered_types) / len(required_types)
        if required_types else 1.0
    )

    return {
        "expected_ids": ",".join(
            f"IDV{i}" for i in sorted(expected_ids)
        ),
        "predicted_ids": ",".join(
            f"IDV{i}" for i in sorted(predicted_ids)
        ),
        "missing_ids": ",".join(
            f"IDV{i}" for i in sorted(missing_ids)
        ),
        "unexpected_ids": ",".join(
            f"IDV{i}" for i in sorted(unexpected_ids)
        ),
        "idv_exact_match": int(idv_exact_match),
        "idv_precision": (
            len(correct_ids) / len(predicted_ids)
            if predicted_ids else 0.0
        ),
        "idv_recall": len(correct_ids) / len(expected_ids),
        "fault_type_label_coverage": type_label_coverage,
    }


# ---------------- Main evaluation ----------------

def main():
    print("Loading knowledge base...")
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks.")

    print("Embedding knowledge base...")
    document_embeddings = ollama_embed(
        [chunk["text"] for chunk in chunks]
    )

    if len(document_embeddings) != len(chunks):
        raise RuntimeError(
            "Embedding count does not match chunk count."
        )

    print("Loading CrossEncoder...")
    reranker = CrossEncoder(RERANK_MODEL)

    results = []

    for number, test_case in enumerate(TEST_CASES, start=1):
        question = test_case["question"]

        print(
            f"\nQuestion {number}/{len(TEST_CASES)}: "
            f"{question}"
        )

        query_embedding = ollama_embed([question])[0]

        scores = cosine_scores(
            query_embedding,
            document_embeddings,
        )

        candidate_indices = np.argsort(scores)[::-1][:TOP_K]

        pairs = [
            (question, chunks[int(i)]["text"])
            for i in candidate_indices
        ]

        rerank_scores = reranker.predict(pairs)

        reranked_order = np.argsort(rerank_scores)[::-1]
        reranked_indices = candidate_indices[reranked_order]

        methods = {
            "standard_rag": candidate_indices[:FINAL_K],
            "reranked_rag": reranked_indices[:FINAL_K],
        }

        for method, indices in methods.items():
            context, sources = build_context(indices, chunks)

            start = time.time()
            answer = generate_answer(question, context)
            latency = time.time() - start

            metrics = evaluate_answer(answer, test_case)

            row = {
                "question_id": number,
                "method": method,
                "question": question,
                "answer": answer,
                **metrics,
                "context_sources": sources,
                "context_text": context,
                "answer_latency_seconds": round(latency, 3),
            }

            results.append(row)

            print(f"  Method: {method}")
            print(f"  Expected IDs: {metrics['expected_ids']}")
            print(f"  Predicted IDs: {metrics['predicted_ids']}")
            print(f"  Exact IDV match: {metrics['idv_exact_match']}")
            print(f"  Answer: {answer}")

    fieldnames = list(results[0].keys())

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 50)
    print("GROUND-TRUTH EVALUATION")
    print("=" * 50)

    for method in ("standard_rag", "reranked_rag"):
        rows = [
            row for row in results
            if row["method"] == method
        ]

        total = len(rows)

        exact_count = sum(
            row["idv_exact_match"] for row in rows
        )

        mean_precision = np.mean([
            row["idv_precision"] for row in rows
        ])

        mean_recall = np.mean([
            row["idv_recall"] for row in rows
        ])

        mean_type_coverage = np.mean([
            row["fault_type_label_coverage"] for row in rows
        ])

        mean_latency = np.mean([
            row["answer_latency_seconds"] for row in rows
        ])

        print(f"\n{method}")
        print(
            f"Exact IDV match: {exact_count}/{total} "
            f"({100 * exact_count / total:.1f}%)"
        )
        print(f"Mean IDV precision: {mean_precision:.3f}")
        print(f"Mean IDV recall: {mean_recall:.3f}")
        print(
            "Fault-type label coverage: "
            f"{100 * mean_type_coverage:.1f}%"
        )
        print(f"Mean answer latency: {mean_latency:.3f}s")

    print(f"\nResults saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
