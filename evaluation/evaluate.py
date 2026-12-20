import csv
import json
import logging

from collections import defaultdict
from pathlib import Path

from app import build_engine

from evaluation.metrics import (
    EvaluationCounts,
    evaluate_token,
    combine_counts,
    calculate_metrics
)

from spellchecker.preprocessing import tokenize_with_positions


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = BASE_DIR / "data" / "english_test.csv"

OUTPUT_DIR = BASE_DIR / "evaluation" / "results"


def load_dataset(path=DATASET_PATH):
    """
    Load labelled English evaluation cases.
    """

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    for row in rows:
        row["expected_errors"] = int(
            row["expected_errors"]
        )

        row["error_annotations"] = json.loads(
            row["error_annotations"]
        )

    return rows


def get_baseline_predictions(baseline, text):
    """
    Return the top-ranked baseline suggestion
    for each token occurrence.
    """

    suggestions = baseline.check_text(text)

    predictions = {}

    for suggestion in suggestions:

        token_index = suggestion.token_index

        # Baseline suggestions are already sorted
        # by lexical score within each token.
        if token_index not in predictions:
            predictions[token_index] = {
                "recommended": suggestion.candidate,
                "error_type": "non_word"
            }

    return predictions


def get_intelligent_predictions(engine, text):
    """
    Convert intelligent correction results into
    token-indexed predictions.
    """

    suggestions = engine.check_text(text)

    return {
        suggestion.token_index: {
            "recommended": suggestion.recommended,
            "error_type": suggestion.error_type
        }
        for suggestion in suggestions
    }


def evaluate_case(row, predictions):
    """
    Evaluate all token occurrences in one sentence.
    """

    tokens = tokenize_with_positions(
        row["input_text"]
    )

    expected = {
        annotation["token_index"]: annotation["expected"]
        for annotation in row["error_annotations"]
    }

    counts = EvaluationCounts()

    token_results = []

    for token in tokens:

        token_index = token.index

        is_actual_error = token_index in expected

        prediction = predictions.get(token_index)

        is_flagged = prediction is not None

        recommended = (
            prediction["recommended"]
            if prediction is not None
            else None
        )

        expected_word = expected.get(token_index)

        current = evaluate_token(
            is_actual_error=is_actual_error,
            is_flagged=is_flagged,
            recommended=recommended,
            expected=expected_word
        )

        combine_counts(counts, current)

        token_results.append({
            "case_id": row["id"],
            "category": row["category"],
            "token_index": token_index,
            "original": token.original,
            "expected": expected_word or "",
            "recommended": recommended or "",
            "error_type": (
                prediction["error_type"]
                if prediction is not None
                else ""
            ),
            "is_actual_error": is_actual_error,
            "is_flagged": is_flagged,
            "correct_recommendation": (
                current.correct_recommendations == 1
            )
        })

    return counts, token_results


def evaluate_model(rows, prediction_function):
    """
    Evaluate a model across all labelled sentences.
    """

    total_counts = EvaluationCounts()

    category_counts = defaultdict(EvaluationCounts)

    detailed_results = []

    for row in rows:

        predictions = prediction_function(
            row["input_text"]
        )

        counts, token_results = evaluate_case(
            row,
            predictions
        )

        combine_counts(total_counts, counts)

        combine_counts(
            category_counts[row["category"]],
            counts
        )

        detailed_results.extend(token_results)

    return {
        "counts": total_counts,
        "metrics": calculate_metrics(total_counts),
        "categories": {
            category: calculate_metrics(counts)
            for category, counts in category_counts.items()
        },
        "details": detailed_results
    }


def save_csv(path, rows):
    """
    Save dictionaries as a UTF-8 CSV report.
    """

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def print_metrics(name, metrics):
    """
    Display evaluation metrics.
    """

    print(f"\n{name}")
    print("-" * 45)

    for metric in (
        "precision",
        "recall",
        "f1_score",
        "correction_accuracy",
        "false_correction_rate",
        "false_warning_rate"
    ):
        print(
            f"{metric:25s}: {metrics[metric]:.4f}"
        )

    print(
        "Unresolved detections:",
        metrics["unresolved_detections"]
    )


def main():

    rows = load_dataset()

    # Both models use the same dictionary.
    engine = build_engine()

    baseline = engine.baseline

    baseline_results = evaluate_model(
        rows,
        lambda text: get_baseline_predictions(
            baseline,
            text
        )
    )

    intelligent_results = evaluate_model(
        rows,
        lambda text: get_intelligent_predictions(
            engine,
            text
        )
    )

    print_metrics(
        "BASELINE SPELL CHECKER",
        baseline_results["metrics"]
    )

    print_metrics(
        "INTELLIGENT SPELL CHECKER",
        intelligent_results["metrics"]
    )

    # Export token-level results.
    save_csv(
        OUTPUT_DIR / "baseline_details.csv",
        baseline_results["details"]
    )

    save_csv(
        OUTPUT_DIR / "intelligent_details.csv",
        intelligent_results["details"]
    )

    # Export category-level comparison.
    comparison = []

    for model_name, results in (
        ("baseline", baseline_results),
        ("intelligent", intelligent_results)
    ):

        for category, metrics in results["categories"].items():

            comparison.append({
                "model": model_name,
                "category": category,
                **metrics
            })

    save_csv(
        OUTPUT_DIR / "category_comparison.csv",
        comparison
    )

    print(
        "\nEvaluation reports saved to:",
        OUTPUT_DIR
    )


if __name__ == "__main__":
    main()
