from pathlib import Path
import csv
from collections import defaultdict, Counter
import statistics

ROOT = Path(__file__).parent


def read_csv(filename):
    path = ROOT / filename
    if not path.exists():
        print(f"\nFILE NOT FOUND: {filename}")
        return []

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def show_grouped_metrics(filename, metrics):
    rows = read_csv(filename)

    print("\n" + "=" * 95)
    print(filename)
    print("Total rows:", len(rows))

    if not rows:
        return

    groups = defaultdict(list)

    for row in rows:
        method = row.get("method", "NO_METHOD")
        groups[method].append(row)

    for method, group in groups.items():
        print("\nMETHOD:", method)
        print("Question count:", len(group))

        for metric in metrics:
            values = [
                number(row.get(metric))
                for row in group
            ]
            values = [v for v in values if v is not None]

            if values:
                print(
                    f"{metric}: "
                    f"mean={statistics.mean(values):.4f}, "
                    f"min={min(values):.4f}, "
                    f"max={max(values):.4f}, "
                    f"n={len(values)}"
                )


def show_categorical(filename, column):
    rows = read_csv(filename)

    print("\n" + "=" * 95)
    print(filename, "-", column)

    if not rows:
        return

    groups = defaultdict(list)

    for row in rows:
        method = row.get("method", "NO_METHOD")
        groups[method].append(row.get(column, ""))

    for method, values in groups.items():
        print("\nMETHOD:", method)
        print(Counter(values))


def show_reranking_ranks():
    rows = read_csv("rag_reranking_evaluation_results.csv")

    print("\n" + "=" * 95)
    print("RERANKING TARGET RANK COMPARISON")

    for column in (
        "target_rank_with_idv_bonus",
        "target_rank_without_idv_bonus",
        "target_rank_after_reranking",
    ):
        values = [
            number(row.get(column))
            for row in rows
        ]
        values = [v for v in values if v is not None]

        if values:
            print(
                column,
                "mean =", round(statistics.mean(values), 4),
                "min =", min(values),
                "max =", max(values),
                "count =", len(values),
                "rank-1 count =", sum(v == 1 for v in values),
            )


def show_timing_runs():
    files = [
        "fair_timing_results.csv",
        "fair_timing_results_run2.csv",
        "fair_timing_results_run3.csv",
    ]

    metrics = [
        "retrieval_seconds",
        "reranking_seconds",
        "generation_seconds",
        "total_pipeline_seconds",
    ]

    print("\n" + "=" * 95)
    print("FAIR TIMING - METHOD-WISE RESULTS")

    for filename in files:
        show_grouped_metrics(filename, metrics)


if __name__ == "__main__":
    show_grouped_metrics(
        "answer_generation_evaluation.csv",
        [
            "idv_correct",
            "fault_type_correct",
            "target_in_context",
            "latency_seconds",
        ],
    )

    show_grouped_metrics(
        "ground_truth_evaluation.csv",
        [
            "idv_exact_match",
            "idv_precision",
            "idv_recall",
            "fault_type_label_coverage",
            "answer_latency_seconds",
        ],
    )

    show_grouped_metrics(
        "retrieval_diagnostic_summary.csv",
        [
            "top10_expected_id_coverage",
            "context_expected_id_coverage",
            "answer_expected_id_coverage",
            "exact_answer_id_match",
            "answer_latency_seconds",
        ],
    )

    show_categorical(
        "groundedness_evaluation.csv",
        "groundedness_verdict",
    )

    show_categorical(
        "abstention_evaluation.csv",
        "abstention_detected",
    )

    show_reranking_ranks()
    show_timing_runs()

    print("\nINSPECTION COMPLETED")