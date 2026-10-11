
from pathlib import Path
import csv
import re
import unicodedata

PROJECT_DIR = Path(
    r"C:\Users\Furkan-KALKAN\Desktop\TEP_PROJECT"
)

INPUT_CSV = PROJECT_DIR / "retrieval_diagnostic_summary.csv"
OUTPUT_CSV = PROJECT_DIR / "answer_validation_results_v2.csv"

# Project working reference.
# Verify these descriptions against an authoritative TEP source
# before using them as final scientific ground truth.
REFERENCE = {
    "IDV1": {
        "variable": "A/C feed ratio, with B composition constant in Stream 4.",
        "fault_type": "step",
    },
    "IDV2": {
        "variable": "B composition, with A/C ratio constant in Stream 4.",
        "fault_type": "step",
    },
    "IDV3": {
        "variable": "D feed temperature in Stream 2.",
        "fault_type": "step",
    },
    "IDV4": {
        "variable": "Reactor cooling-water inlet temperature.",
        "fault_type": "step",
    },
    "IDV5": {
        "variable": "Condenser cooling-water inlet temperature.",
        "fault_type": "step",
    },
    "IDV6": {
        "variable": "A feed loss in Stream 1.",
        "fault_type": "step",
    },
    "IDV7": {
        "variable": "C header pressure loss in Stream 4.",
        "fault_type": "step",
    },
    "IDV8": {
        "variable": "A, B and C feed composition in Stream 4.",
        "fault_type": "random",
    },
    "IDV9": {
        "variable": "D feed temperature in Stream 2.",
        "fault_type": "random",
    },
    "IDV10": {
        "variable": "C feed temperature in Stream 4.",
        "fault_type": "random",
    },
    "IDV11": {
        "variable": "Reactor cooling-water inlet temperature.",
        "fault_type": "random",
    },
    "IDV12": {
        "variable": "Condenser cooling-water inlet temperature.",
        "fault_type": "random",
    },
    "IDV13": {
        "variable": "Reaction kinetics.",
        "fault_type": "slow drift",
    },
    "IDV14": {
        "variable": "Reactor cooling-water valve.",
        "fault_type": "sticking",
    },
    "IDV15": {
        "variable": "Condenser cooling-water valve.",
        "fault_type": "sticking",
    },
}


def normalize(value):
    """Normalize text for robust comparisons."""
    value = unicodedata.normalize("NFKC", value or "")
    value = value.lower().strip()
    value = re.sub(r"[^\w\s/+-]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def parse_id_list(value):
    """Parse IDV1,IDV2 or IDV1; IDV2 into unique IDs."""
    return list(dict.fromkeys(
        re.findall(r"\bIDV\d+\b", value or "", flags=re.I)
    ))


def parse_answer_blocks(answer):
    """
    Support both:
      - IDV1
      - IDV: IDV1
    Extract Variable, Fault type and Evidence from each block.
    """
    answer = answer or ""

    header_pattern = re.compile(
        r"(?im)^\s*-\s*(?:IDV\s*:\s*)?(IDV\d+)\b"
    )
    matches = list(header_pattern.finditer(answer))
    blocks = []

    for index, match in enumerate(matches):
        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(answer)
        )
        block_text = answer[start:end]

        variable_match = re.search(
            r"(?im)^\s*Variable\s*:\s*(.+?)\s*$",
            block_text,
        )
        fault_match = re.search(
            r"(?im)^\s*Fault\s*type\s*:\s*(.+?)\s*$",
            block_text,
        )
        evidence_match = re.search(
            r"(?im)^\s*Evidence\s*:\s*(.+?)\s*$",
            block_text,
        )

        blocks.append({
            "idv": match.group(1).upper(),
            "variable": (
                variable_match.group(1).strip()
                if variable_match else ""
            ),
            "fault_type": (
                fault_match.group(1).strip().rstrip(".")
                if fault_match else ""
            ),
            "evidence": (
                evidence_match.group(1).strip()
                if evidence_match else ""
            ),
            "block_text": block_text,
        })

    return blocks


def contains_contradiction(answer):
    """Flag common phrases that may contradict a listed diagnosis."""
    text = normalize(answer)

    contradiction_phrases = [
        "no matching disturbance can be identified",
        "no matching disturbance can be identified from the given information",
        "there are no disturbances that",
        "no matching disturbances can be identified",
        "does not contain any",
        "no matching disturbance can be identified from the given information",
    ]

    return any(phrase in text for phrase in contradiction_phrases)


def evidence_conflicts_with_reference(evidence, expected_fault):
    """
    Flag evidence that explicitly names a different known fault type.
    This is a heuristic, not a complete semantic evidence evaluation.
    """
    evidence_norm = normalize(evidence)
    expected_norm = normalize(expected_fault)

    known_types = [
        "slow drift",
        "sticking",
        "random",
        "step",
    ]

    mentioned_types = [
        fault for fault in known_types
        if fault in evidence_norm
    ]

    return any(
        fault != expected_norm
        for fault in mentioned_types
    )


if not INPUT_CSV.exists():
    raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

results = []

with INPUT_CSV.open(
    "r", encoding="utf-8-sig", newline=""
) as file:
    reader = csv.DictReader(file)

    required_columns = {
        "question_id",
        "method",
        "question",
        "expected_ids",
        "answer",
    }
    missing = required_columns - set(reader.fieldnames or [])

    if missing:
        raise ValueError(
            f"Missing required CSV columns: {sorted(missing)}"
        )

    for row in reader:
        expected_ids = parse_id_list(row.get("expected_ids", ""))
        answer = row.get("answer", "")
        blocks = parse_answer_blocks(answer)

        predicted_ids = list(dict.fromkeys(
            block["idv"] for block in blocks
        ))

        unexpected_ids = [
            idv for idv in predicted_ids
            if idv not in expected_ids
        ]
        missing_ids = [
            idv for idv in expected_ids
            if idv not in predicted_ids
        ]

        contradiction = contains_contradiction(answer)

        # Preserve a row even if no answer block can be parsed.
        if not blocks:
            results.append({
                "question_id": row.get("question_id", ""),
                "method": row.get("method", ""),
                "question": row.get("question", ""),
                "expected_ids": ",".join(expected_ids),
                "predicted_ids": "",
                "unexpected_ids": ",".join(unexpected_ids),
                "missing_ids": ",".join(missing_ids),
                "idv": "",
                "predicted_variable": "",
                "reference_variable": "",
                "predicted_fault_type": "",
                "reference_fault_type": "",
                "variable_check": "NOT_CHECKED",
                "fault_type_check": "NOT_CHECKED",
                "evidence_check": "NOT_CHECKED",
                "contradiction_flag": contradiction,
                "status": "REVIEW_PARSE",
                "answer": answer,
            })
            continue

        for block in blocks:
            idv = block["idv"]
            reference = REFERENCE.get(idv)

            if reference is None:
                variable_check = "REVIEW_NO_REFERENCE"
                fault_check = "REVIEW_NO_REFERENCE"
                evidence_check = "REVIEW_NO_REFERENCE"
            else:
                predicted_variable = normalize(block["variable"])
                reference_variable = normalize(reference["variable"])

                variable_check = (
                    "PASS"
                    if predicted_variable == reference_variable
                    else "MISMATCH"
                    if predicted_variable and reference_variable
                    else "REVIEW_MISSING_FIELD"
                )

                predicted_fault = normalize(block["fault_type"])
                reference_fault = normalize(reference["fault_type"])

                fault_check = (
                    "PASS"
                    if predicted_fault == reference_fault
                    else "MISMATCH"
                    if predicted_fault and reference_fault
                    else "REVIEW_MISSING_FIELD"
                )

                if not block["evidence"]:
                    evidence_check = "REVIEW_NO_EVIDENCE"
                elif evidence_conflicts_with_reference(
                    block["evidence"], reference["fault_type"]
                ):
                    evidence_check = "MISMATCH"
                else:
                    evidence_check = "REVIEW_MANUAL"

            if (
                variable_check == "MISMATCH"
                or fault_check == "MISMATCH"
                or evidence_check == "MISMATCH"
            ):
                status = "MISMATCH"

            else:
                status = "PASS"

            results.append({
                "question_id": row.get("question_id", ""),
                "method": row.get("method", ""),
                "question": row.get("question", ""),
                "expected_ids": ",".join(expected_ids),
                "predicted_ids": ",".join(predicted_ids),
                "unexpected_ids": ",".join(unexpected_ids),
                "missing_ids": ",".join(missing_ids),
                "idv": idv,
                "predicted_variable": block["variable"],
                "reference_variable": (
                    reference["variable"] if reference else ""
                ),
                "predicted_fault_type": block["fault_type"],
                "reference_fault_type": (
                    reference["fault_type"] if reference else ""
                ),
                "variable_check": variable_check,
                "fault_type_check": fault_check,
                "evidence_check": evidence_check,
                "contradiction_flag": contradiction,
                "status": status,
                "answer": answer,
            })


fieldnames = [
    "question_id",
    "method",
    "question",
    "expected_ids",
    "predicted_ids",
    "unexpected_ids",
    "missing_ids",
    "idv",
    "predicted_variable",
    "reference_variable",
    "predicted_fault_type",
    "reference_fault_type",
    "variable_check",
    "fault_type_check",
    "evidence_check",
    "contradiction_flag",
    "status",
    "answer",
]

with OUTPUT_CSV.open(
    "w", encoding="utf-8-sig", newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

pass_count = sum(r["status"] == "PASS" for r in results)
mismatch_count = sum(r["status"] == "MISMATCH" for r in results)
review_count = sum(
    r["status"].startswith("REVIEW") or r["status"] == "REVIEW"
    for r in results
)

print(f"Validation CSV saved: {OUTPUT_CSV}")
print(f"Answer IDV blocks checked: {len(results)}")
print(f"PASS: {pass_count}")
print(f"MISMATCH: {mismatch_count}")
print(f"REVIEW: {review_count}")
print(
    "Rows with unexpected IDs: "
    f"{sum(bool(r['unexpected_ids']) for r in results)}"
)
print(
    "Rows with contradiction flags: "
    f"{sum(bool(r['contradiction_flag']) for r in results)}"
)
