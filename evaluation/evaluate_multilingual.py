import json
from pathlib import Path

from app import build_engine
from evaluation.evaluate import (
    load_dataset,
    evaluate_model,
    get_intelligent_predictions,
    save_csv,
    print_metrics
)
from spellchecker.multilingual import (
    HindiVocabulary,
    MultilingualCorrectionEngine
)


BASE_DIR = Path(__file__).resolve().parents[1]

DATASET = BASE_DIR / "data" / "multilingual_test.csv"
OUTPUT_DIR = BASE_DIR / "evaluation" / "results" / "multilingual_v1"


def main():
    rows = load_dataset(DATASET)

    english_engine = build_engine()

    hindi_vocabulary = HindiVocabulary()
    hindi_vocabulary.load_words(
        str(BASE_DIR / "data" / "hindi_vocabulary.txt")
    )

    engine = MultilingualCorrectionEngine(
        english_engine=english_engine,
        hindi_vocabulary=hindi_vocabulary
    )

    results = evaluate_model(
        rows,
        lambda text: get_intelligent_predictions(engine, text)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_file = OUTPUT_DIR / "metrics.json"

    metrics_file.write_text(
        json.dumps(
            {
                "version": "multilingual_v1",
                "description": (
                    "Script-aware Hindi-English correction "
                    "with Hindi vocabulary and grapheme edit distance"
                ),
                "dataset": "multilingual_test.csv",
                "metrics": results["metrics"]
            },
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    save_csv(
        OUTPUT_DIR / "details.csv",
        results["details"]
    )

    print_metrics(
        "MULTILINGUAL V1",
        results["metrics"]
    )

    print("\nResults saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

