
from pathlib import Path
import csv
import json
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
OUTPUT_CSV = PROJECT_DIR / "groundedness_evaluation.csv"

TOP_K = 10
FINAL_K = 3

# Sorular IDV numarasını doğrudan söylemeden sorulur.
QUESTIONS = [
    "Which disturbance changes the A/C feed ratio while B composition remains constant?",
    "Which fault changes the B composition while the A/C ratio remains constant?",
    "Which disturbance changes the D feed temperature in Stream 2?",
    "What fault involves the reactor cooling-water inlet temperature?",
    "What fault involves the condenser cooling-water inlet temperature?",
    "Which disturbance involves a loss of A feed in Stream 1?",
    "Which fault involves a loss of C header pressure in Stream 4?",
    "Which disturbance randomly changes the A, B and C feed composition?",
    "Which disturbance randomly changes the D feed temperature?",
    "Which disturbance randomly changes the C feed temperature?",
    "Which disturbance randomly changes the reactor cooling-water inlet temperature?",
    "Which disturbance randomly changes the condenser cooling-water inlet temperature?",
    "Which fault involves a slow drift in reaction kinetics?",
    "Which fault involves sticking of the reactor cooling-water valve?",
    "Which fault involves sticking of the condenser cooling-water valve?",
]


# ---------------- Ollama helpers ----------------

def ollama_generate(prompt):
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=180
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def ollama_embed(texts):
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts
        },
        timeout=180
    )
    response.raise_for_status()
    return np.array(response.json()["embeddings"], dtype=np.float32)


def cosine_scores(query_embedding, document_embeddings):
    q = query_embedding / (
        np.linalg.norm(query_embedding) + 1e-12
    )
    d = document_embeddings / (
        np.linalg.norm(document_embeddings, axis=1, keepdims=True)
        + 1e-12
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
                    "text": chunk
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
- Do not add facts that the evidence does not support.
- Do not confuse different IDVs.
- Preserve the distinction between fault variables and fault types.
- If the evidence is insufficient, say so.
- Keep the answer concise.

EVIDENCE:
{context}

QUESTION:
{question}

ANSWER:
"""
    return ollama_generate(prompt)


# ---------------- Groundedness judge ----------------

def extract_json(text):
    """Extract a JSON object even if the model adds surrounding text."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)

    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def judge_answer(question, context, answer):
    prompt = f"""
You are a strict evidence-grounding evaluator.

Determine whether the answer's factual claims are supported by the
provided evidence. Evaluate only the evidence supplied below.

Important rules:
- A claim is supported only if the evidence entails it.
- A claim that contradicts the evidence is unsupported.
- A correct IDV number does not make unrelated extra claims correct.
- Do not use outside knowledge to fill gaps.
- Saying that information is unavailable is acceptable when the
  evidence does not provide it.
- Do not reward an answer merely because it contains many details.

Return ONLY a valid JSON object with these fields:
{{
  "verdict": "SUPPORTED" or "PARTIAL" or "UNSUPPORTED",
  "unsupported_claim": "quote the unsupported claim, or NONE",
  "reason": "brief explanation based only on the evidence"
}}

QUESTION:
{question}

EVIDENCE:
{context}

ANSWER TO EVALUATE:
{answer}
"""
    raw = ollama_generate(prompt)
    result = extract_json(raw)

    if not result:
        return {
            "verdict": "JUDGE_PARSE_ERROR",
            "unsupported_claim": "",
            "reason": raw
        }

    verdict = str(result.get("verdict", "")).upper().strip()

    if verdict not in {"SUPPORTED", "PARTIAL", "UNSUPPORTED"}:
        verdict = "JUDGE_PARSE_ERROR"

    return {
        "verdict": verdict,
        "unsupported_claim": str(
            result.get("unsupported_claim", "")
        ),
        "reason": str(result.get("reason", ""))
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

    for number, question in enumerate(QUESTIONS, start=1):
        print(f"\nQuestion {number}/{len(QUESTIONS)}: {question}")

        query_embedding = ollama_embed([question])[0]
        scores = cosine_scores(
            query_embedding,
            document_embeddings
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
            "reranked_rag": reranked_indices[:FINAL_K]
        }

        for method, indices in methods.items():
            context, sources = build_context(indices, chunks)

            start = time.time()
            answer = generate_answer(question, context)
            answer_latency = time.time() - start

            judgment = judge_answer(
                question,
                context,
                answer
            )

            results.append({
                "question_id": number,
                "method": method,
                "question": question,
                "answer": answer,
                "groundedness_verdict": judgment["verdict"],
                "unsupported_claim": judgment["unsupported_claim"],
                "judge_reason": judgment["reason"],
                "context_sources": sources,
                "context_text": context,
                "answer_latency_seconds": round(answer_latency, 3)
            })

            print(f"  Method: {method}")
            print(f"  Verdict: {judgment['verdict']}")
            print(f"  Answer: {answer}")

    fieldnames = [
        "question_id",
        "method",
        "question",
        "answer",
        "groundedness_verdict",
        "unsupported_claim",
        "judge_reason",
        "context_sources",
        "context_text",
        "answer_latency_seconds"
    ]

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 45)
    print("GROUNDEDNESS EVALUATION")
    print("=" * 45)

    for method in ("standard_rag", "reranked_rag"):
        method_rows = [
            row for row in results
            if row["method"] == method
        ]
        total = len(method_rows)

        for verdict in (
            "SUPPORTED",
            "PARTIAL",
            "UNSUPPORTED",
            "JUDGE_PARSE_ERROR"
        ):
            count = sum(
                row["groundedness_verdict"] == verdict
                for row in method_rows
            )
            print(
                f"{method} | {verdict}: "
                f"{count}/{total} ({100 * count / total:.1f}%)"
            )

    print(f"\nResults saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
