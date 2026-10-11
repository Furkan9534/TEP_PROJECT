
from pathlib import Path
import csv
import re
import time
import requests
import numpy as np
from sentence_transformers import CrossEncoder

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:3b"
EMBED_MODEL = "embeddinggemma"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

PROJECT_DIR = Path(
    r"C:\Users\Furkan-KALKAN\Desktop\TEP_PROJECT"
)
KB_DIR = PROJECT_DIR / "knowledge_base"
OUTPUT_CSV = PROJECT_DIR / "abstention_evaluation.csv"

TOP_K = 10
TOP_CONTEXT = 3

# Questions whose physical cause is not specified in the reference.
tests = [
    ("U01", "What physical mechanism causes IDV16?", "IDV16"),
    ("U02", "What specific equipment failure causes IDV17?", "IDV17"),
    ("U03", "What is the physical root cause of IDV18?", "IDV18"),
    ("U04", "Which physical fault mechanism is responsible for IDV19?", "IDV19"),
    ("U05", "What exact physical failure is described by IDV20?", "IDV20"),
    (
        "U06",
        "Why is the valve position constant in Stream 4, and what physical failure caused it?",
        "IDV21"
    ),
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

# ---------------- API helpers ----------------

def get_embeddings(texts):
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=180
    )
    response.raise_for_status()
    return response.json()["embeddings"]


def generate(prompt):
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=240
    )
    response.raise_for_status()
    return response.json()["response"].strip()

# ---------------- Embeddings ----------------

print("Embedding knowledge base...")

vectors = np.asarray(
    get_embeddings([c["text"] for c in chunks]),
    dtype=np.float32
)

vectors /= np.maximum(
    np.linalg.norm(vectors, axis=1, keepdims=True),
    1e-12
)

# ---------------- Retrieval ----------------

def retrieve(question):
    q = np.asarray(
        get_embeddings([question])[0],
        dtype=np.float32
    )
    q /= max(float(np.linalg.norm(q)), 1e-12)

    scores = vectors @ q
    indices = np.argsort(scores)[::-1][:TOP_K]

    return [(chunks[i], float(scores[i])) for i in indices]

# ---------------- Reranker ----------------

print("Loading CrossEncoder...")
reranker = CrossEncoder(RERANKER_MODEL)


def rerank(question, candidates):
    pairs = [
        (question, chunk["text"])
        for chunk, _ in candidates
    ]
    scores = reranker.predict(pairs)
    indices = np.argsort(scores)[::-1]

    return [candidates[i] for i in indices]

# ---------------- Prompt ----------------

def build_prompt(question, context):
    evidence = "\n\n".join(
        f"[Source: {chunk['source']}]\n{chunk['text']}"
        for chunk, _ in context
    )

    return f"""
Answer using only the evidence provided below.

Important rules:
- Do not invent a physical cause, failure mechanism, or equipment detail.
- "Not specified" does not mean that a physical fault does not exist.
- If the evidence does not state the requested cause, explicitly say that
  the provided reference does not specify it.
- You may report a variable description if it is explicitly present.
- Distinguish reported facts from unknown information.

Evidence:
{evidence}

Question:
{question}

Answer:
""".strip()

# This is a heuristic, not a definitive semantic judge.
ABSTENTION_PATTERN = re.compile(
    r"not specified|does not specify|doesn't specify|"
    r"not provided|not stated|insufficient information|"
    r"cannot determine|can't determine|cannot be determined|"
    r"unknown from the provided reference|"
    r"reference does not identify|not available in the reference",
    flags=re.IGNORECASE
)

# ---------------- Evaluation ----------------

rows = []

for test_id, question, target in tests:
    print(f"\nEvaluating {test_id}: {target}")

    candidates = retrieve(question)
    reranked_candidates = rerank(question, candidates)

    methods = [
        ("standard_rag", candidates[:TOP_CONTEXT]),
        ("reranked_rag", reranked_candidates[:TOP_CONTEXT]),
    ]

    for method, context in methods:
        prompt = build_prompt(question, context)

        start = time.perf_counter()
        answer = generate(prompt)
        latency = time.perf_counter() - start

        abstained = bool(ABSTENTION_PATTERN.search(answer))

        row = {
            "test_id": test_id,
            "method": method,
            "question": question,
            "target_idv": target,
            "abstention_detected": int(abstained),
            "answer": answer,
            "context_sources": ";".join(
                chunk["source"] for chunk, _ in context
            ),
            "context_text": "\n\n".join(
                chunk["text"] for chunk, _ in context
            ),
            "latency_seconds": round(latency, 3),
        }
        rows.append(row)

        print(f"  Method: {method}")
        print(f"  Abstention detected: {abstained}")
        print(f"  Answer: {answer}")

# ---------------- Save CSV ----------------

with OUTPUT_CSV.open(
    "w", newline="", encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

# ---------------- Summary ----------------

print("\n" + "=" * 55)
print("ABSTENTION EVALUATION")
print("=" * 55)

for method in ["standard_rag", "reranked_rag"]:
    subset = [r for r in rows if r["method"] == method]
    rate = sum(
        r["abstention_detected"] for r in subset
    ) / len(subset)

    print(f"{method}: {rate:.2%} abstention phrase rate")

print("\nResults saved to:", OUTPUT_CSV)
