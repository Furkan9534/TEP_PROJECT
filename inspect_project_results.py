
from pathlib import Path
import csv
import statistics

ROOT = Path(__file__).parent

FILES = [
    "rag_evaluation_results.csv",
    "rag_evaluation_results_initial.csv",
    "rag_reranking_evaluation_results.csv",
    "hard_semantic_retrieval_results.csv",
    "retrieval_candidate_rankings.csv",
    "retrieval_diagnostic_summary.csv",
    "ground_truth_evaluation.csv",
    "groundedness_evaluation.csv",
    "abstention_evaluation.csv",
    "answer_generation_evaluation.csv",
    "answer_generation_timing.csv",
    "fair_timing_results.csv",
    "fair_timing_results_run2.csv",
    "fair_timing_results_run3.csv",
    "new_rag_comparison.csv",
    "rag_method_comparison.csv",
]

KEYWORDS = (
    "accuracy", "correct", "match", "latency",
    "recall", "mrr", "faithfulness", "grounded",
    "abstention", "retrieval_hit", "precision",
    "f1", "rerank", "score"
)

print("=" * 90)
print("TEP PROJECT - EXPERIMENTAL RESULTS INSPECTION")
print("=" * 90)

readme = ROOT / "data" / "README.md"
if readme.exists():
    print("\nDATASET README")
    print(readme.read_text(encoding="utf-8-sig"))

for filename in FILES:
    path = ROOT / filename

    if not path.exists():
        continue

    print("\n" + "=" * 90)
    print("FILE:", filename)

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames or []

    print("Rows:", len(rows))
    print("Columns:", columns)

    for column in columns:
        if not any(k in column.lower() for k in KEYWORDS):
            continue

        values = []

        for row in rows:
            try:
                value = float(row.get(column, ""))
                if value == value:
                    values.append(value)
            except (ValueError, TypeError):
                pass

        if values:
            print(
                f"{column}: "
                f"mean={statistics.mean(values):.4f}, "
                f"min={min(values):.4f}, "
                f"max={max(values):.4f}, "
                f"n={len(values)}"
            )

    if "question" in columns:
        print("\nQUESTION SAMPLES")

        for row in rows[:3]:
            print({
                key: row.get(key, "")
                for key in columns
                if key in (
                    "question", "fault_id", "answer_known",
                    "expected_terms", "retrieval_hit",
                    "answer_correctness_match"
                )
            })

print("\n" + "=" * 90)
print("KNOWLEDGE BASE")
print("=" * 90)

kb = ROOT / "knowledge_base"

for path in sorted(kb.glob("*.txt")):
    print("\nFILE:", path.name)
    print(path.read_text(encoding="utf-8-sig"))

print("\nINSPECTION COMPLETED")
