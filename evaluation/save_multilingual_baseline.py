import json
from pathlib import Path

from app import build_engine
from evaluation.evaluate import (
    load_dataset,
    evaluate_model,
    get_intelligent_predictions
)


BASE_DIR = Path(__file__).resolve().parents[1]

DATASET = BASE_DIR / "data" / "multilingual_test.csv"

OUTPUT_DIR = (
    BASE_DIR
    / "evaluation"
    / "results"
    / "multilingual_v0"
)


def main():
    rows = load_dataset(DATASET)

    engine = build_engine()

    results = evaluate_model(
        rows,
        lambda text: get_intelligent_predictions(
            engine, text
        )
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = OUTPUT_DIR / "metrics.json"

    import csv

    details_file = OUTPUT_DIR / "details.csv"

    with details_file.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results["details"][0].keys())
        )

        writer.writeheader()
        writer.writerows(results["details"])

    print("Details saved to:", details_file)

    output_file.write_text(
        json.dumps(
            {
                "version": "multilingual_v0",
                "description": (
                    "English-oriented correction engine "
                    "with Unicode-aware tokenization"
                ),
                "dataset": "multilingual_test.csv",
                "metrics": results["metrics"]
            },
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("Baseline saved to:", output_file)


if __name__ == "__main__":
    main()

