from pathlib import Path
import csv
import re
from collections import defaultdict

PROJECT_DIR = Path(
    r"C:\Users\Furkan-KALKAN\Desktop\TEP_PROJECT"
)

INPUT_FILE = PROJECT_DIR / "answer_generation_evaluation.csv"
OUTPUT_FILE = PROJECT_DIR / "new_rag_comparison.csv"


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


rows = read_csv(INPUT_FILE)

if not rows:
    raise RuntimeError("The evaluation CSV is empty.")

results = []

for method in ("standard_rag", "reranked_rag"):
    method_rows = [
        row for row in rows
        if row["method"] == method
    ]

    if not method_rows:
        raise RuntimeError(f"No rows found for {method}")

    count = len(method_rows)

    idv_accuracy = sum(
        int(row["idv_correct"]) for row in method_rows
    ) / count

    fault_type_accuracy = sum(
        int(row["fault_type_correct"]) for row in method_rows
    ) / count

    joint_accuracy = sum(
        1
        for row in method_rows
        if int(row["idv_correct"]) == 1
        and int(row["fault_type_correct"]) == 1
    ) / count

    target_retrieval_rate = sum(
        int(row["target_in_context"]) for row in method_rows
    ) / count

    avg_answer_latency = sum(
        float(row["latency_seconds"]) for row in method_rows
    ) / count


    # Count all IDV identifiers in each generated answer.
    extra_idv_answers = 0

    for row in method_rows:
        answer_text = row["answer"]

        matches = re.findall(
            r"IDV\s*[-:]?\s*(\d+)",
            answer_text,
            re.IGNORECASE
        )

        found_ids = set()

        for match in matches:
            found_ids.add(int(match))

        expected_id = int(row["expected_idv"].replace("IDV", ""))

        if any(identifier != expected_id for identifier in found_ids):
            extra_idv_answers += 1

    results.append({
        "method": method,
        "question_count": count,
        "idv_accuracy": round(idv_accuracy, 4),
        "fault_type_accuracy": round(fault_type_accuracy, 4),
        "joint_accuracy": round(joint_accuracy, 4),
        "target_retrieval_rate": round(target_retrieval_rate, 4),
        "answers_with_extra_ids": extra_idv_answers,
        "extra_id_answer_rate": round(extra_idv_answers / count, 4),
        "average_answer_latency_seconds": round(avg_answer_latency, 3),
    })


with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)


print("=" * 55)
print("NEW RAG COMPARISON")
print("=" * 55)

for result in results:
    print()
    for key, value in result.items():
        print(f"{key}: {value}")

print("\nResults saved to:", OUTPUT_FILE)