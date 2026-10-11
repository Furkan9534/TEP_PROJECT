
from pathlib import Path
import csv
from collections import defaultdict

PROJECT_DIR = Path(
    r"C:\Users\Furkan-KALKAN\Desktop\TEP_PROJECT"
)

SUMMARY_FILE = PROJECT_DIR / "retrieval_diagnostic_summary.csv"
VALIDATION_FILE = PROJECT_DIR / "answer_validation_results_v2.csv"
OUTPUT_FILE = PROJECT_DIR / "rag_method_comparison.csv"


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


summary_rows = read_csv(SUMMARY_FILE)
validation_rows = read_csv(VALIDATION_FILE)

# One summary record per question and method.
validation_by_answer = defaultdict(list)

for row in validation_rows:
    key = (row["question_id"], row["method"])
    validation_by_answer[key].append(row)

results = []

for method in ("standard_rag", "reranked_rag"):
    rows = [
        r for r in summary_rows
        if r["method"] == method
    ]

    exact_matches = sum(
        r["exact_answer_id_match"].strip() == "1"
        for r in rows
    )

    expected_found = sum(
        r["answer_expected_id_coverage"].strip() == "1.0"
        for r in rows
    )

    extra_id_answers = sum(
        bool(r["unexpected_answer_ids"].strip())
        for r in rows
    )

    contradictions = 0
    evidence_mismatches = 0

    for r in rows:
        key = (r["question_id"], method)
        answer_checks = validation_by_answer.get(key, [])

        if any(
            x["contradiction_flag"].strip().lower() == "true"
            for x in answer_checks
        ):
            contradictions += 1

        if any(
            x["evidence_check"].strip() == "MISMATCH"
            for x in answer_checks
        ):
            evidence_mismatches += 1

    avg_latency = (
        sum(float(r["answer_latency_seconds"]) for r in rows)
        / len(rows)
        if rows else 0
    )

    results.append({
        "method": method,
        "question_count": len(rows),
        "exact_matches": exact_matches,
        "exact_match_rate": round(exact_matches / len(rows), 4),
        "expected_ids_found": expected_found,
        "expected_id_recall": round(expected_found / len(rows), 4),
        "answers_with_extra_ids": extra_id_answers,
        "extra_id_answer_rate": round(extra_id_answers / len(rows), 4),
        "answers_with_contradictions": contradictions,
        "answers_with_evidence_mismatches": evidence_mismatches,
        "average_latency_seconds": round(avg_latency, 3),
    })

with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("Comparison saved:", OUTPUT_FILE)
for result in results:
    print("\n", result)
