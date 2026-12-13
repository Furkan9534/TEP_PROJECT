
from pathlib import Path
import csv
import re
from collections import defaultdict

ROOT = Path(__file__).parent
INPUT = ROOT / "answer_generation_evaluation.csv"
OUTPUT = ROOT / "joint_fault_accuracy_results.csv"

# IDV -> expected fault type
FAULT_TYPES = {
    1: "step",
    2: "step",
    3: "step",
    4: "step",
    5: "step",
    6: "step",
    7: "step",
    8: "random",
    9: "random",
    10: "random",
    11: "random",
    12: "random",
    13: "slow drift",
    14: "sticking",
    15: "sticking",
}

def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

def extract_idvs(text):
    return {
        int(x)
        for x in re.findall(r"\bIDV[\s_-]*(\d+)\b", text, re.I)
    }

def fault_type_matches(answer, expected_id):
    expected = FAULT_TYPES.get(expected_id)
    if not expected:
        return False

    text = normalize(answer)

    patterns = {
        "step": [r"\bstep\b", r"\bstep change\b"],
        "random": [r"\brandom\b"],
        "slow drift": [r"\bslow drift\b", r"\bdrift\b"],
        "sticking": [r"\bsticking\b", r"\bstuck\b"],
    }

    return any(
        re.search(pattern, text)
        for pattern in patterns[expected]
    )

def main():
    with INPUT.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    grouped = defaultdict(list)
    output_rows = []

    for row in rows:
        method = row["method"]
        expected_id_match = re.search(r"\d+", row["expected_idv"])
        if not expected_id_match:
            print("Invalid expected_idv:", row["expected_idv"])
            continue

        expected_id = int(expected_id_match.group())

        answer = row["answer"]
        predicted_ids = extract_idvs(answer)

        idv_correct = expected_id in predicted_ids
        type_correct = fault_type_matches(answer, expected_id)
        joint_correct = idv_correct and type_correct

        result = {
            "method": method,
            "question_id": row["question_id"],
            "expected_idv": expected_id,
            "predicted_ids": "|".join(map(str, sorted(predicted_ids))),
            "expected_fault_type": FAULT_TYPES.get(expected_id, ""),
            "idv_correct": int(idv_correct),
            "fault_type_correct_for_expected_id": int(type_correct),
            "joint_correct": int(joint_correct),
            "answer": answer,
        }

        output_rows.append(result)
        grouped[method].append(result)

    fields = list(output_rows[0].keys())

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print("=" * 70)
    print("JOINT IDV + FAULT TYPE EVALUATION")
    print("=" * 70)

    for method, results in grouped.items():
        total = len(results)
        idv = sum(x["idv_correct"] for x in results)
        fault_type = sum(
            x["fault_type_correct_for_expected_id"] for x in results
        )
        joint = sum(x["joint_correct"] for x in results)

        print(f"\nMETHOD: {method}")
        print(f"Questions: {total}")
        print(f"IDV accuracy: {idv}/{total} = {idv/total:.2%}")
        print(f"Fault type accuracy: {fault_type}/{total} = {fault_type/total:.2%}")
        print(f"Joint accuracy: {joint}/{total} = {joint/total:.2%}")

    print("\nSaved:", OUTPUT.name)

if __name__ == "__main__":
    main()
