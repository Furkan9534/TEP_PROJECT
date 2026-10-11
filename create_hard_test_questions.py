
import csv
from pathlib import Path

PROJECT_DIR = Path(
    r"C:\Users\Furkan-KALKAN\Desktop\TEP_PROJECT"
)

OUTPUT_FILE = PROJECT_DIR / "hard_test_questions.csv"

questions = [
    {
        "question_id": 1,
        "question": "Which fault changes the relative feed proportions in Stream 4 without changing the proportion of component B?",
        "expected_ids": "IDV1",
        "expected_fault_type": "step",
    },
    {
        "question_id": 2,
        "question": "Which disturbance affects component B in Stream 4 while the A-to-C feed ratio is maintained?",
        "expected_ids": "IDV2",
        "expected_fault_type": "step",
    },

{
    "question_id": 3,
    "question": "Which disturbance causes an abrupt change in the temperature of the D feed entering through Stream 2?",
    "expected_ids": "IDV3",
    "expected_fault_type": "step",
},
    {
        "question_id": 4,
        "question": "Which fault abruptly changes the temperature of the cooling water entering the reactor?",
        "expected_ids": "IDV4",
        "expected_fault_type": "step",
    },
    {
        "question_id": 5,
        "question": "Which fault abruptly changes the temperature of the cooling water entering the condenser?",
        "expected_ids": "IDV5",
        "expected_fault_type": "step",
    },

    {
        "question_id": 6,
        "question": "Which fault represents a reduction in the supply of component A through Stream 1?",
        "expected_ids": "IDV6",
        "expected_fault_type": "step",
    },
    {
        "question_id": 7,
        "question": "Which disturbance reduces the pressure available in the C feed header?",
        "expected_ids": "IDV7",
        "expected_fault_type": "step",
    },
    {
        "question_id": 8,
        "question": "Which fault introduces random variation in the feed mixture containing A, B, and C?",
        "expected_ids": "IDV8",
        "expected_fault_type": "random",
    },
    {
        "question_id": 9,
        "question": "Which fault causes irregular changes in the temperature of the D feed?",
        "expected_ids": "IDV9",
        "expected_fault_type": "random",
    },
    {
        "question_id": 10,
        "question": "Which disturbance randomly affects the temperature of the C feed entering Stream 4?",
        "expected_ids": "IDV10",
        "expected_fault_type": "random",
    },
    {
        "question_id": 11,
        "question": "Which fault causes random changes in the temperature of the water used to cool the reactor?",
        "expected_ids": "IDV11",
        "expected_fault_type": "random",
    },
    {
        "question_id": 12,
        "question": "Which disturbance randomly changes the temperature of the water entering the condenser cooling system?",
        "expected_ids": "IDV12",
        "expected_fault_type": "random",
    },
    {
        "question_id": 13,
        "question": "Which fault describes a gradual change in the reaction kinetics rather than an abrupt change?",
        "expected_ids": "IDV13",
        "expected_fault_type": "slow drift",
    },
    {
        "question_id": 14,
        "question": "Which fault concerns a reactor cooling-water valve that no longer responds normally and becomes stuck?",
        "expected_ids": "IDV14",
        "expected_fault_type": "sticking",
    },
    {
        "question_id": 15,
        "question": "Which fault concerns a stuck valve in the condenser cooling-water system?",
        "expected_ids": "IDV15",
        "expected_fault_type": "sticking",
    },
]

with OUTPUT_FILE.open(
    "w", newline="", encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "question_id",
            "question",
            "expected_ids",
            "expected_fault_type",
        ],
    )
    writer.writeheader()
    writer.writerows(questions)

print(f"Created: {OUTPUT_FILE}")
print(f"Number of questions: {len(questions)}")
