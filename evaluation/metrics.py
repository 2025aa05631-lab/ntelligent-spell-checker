from dataclasses import dataclass
from typing import Optional


@dataclass
class EvaluationCounts:
    """
    Aggregated token-level evaluation counts.
    """

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    actual_errors: int = 0
    correct_recommendations: int = 0

    unresolved_detections: int = 0
    false_corrections: int = 0
    false_warnings: int = 0


def safe_divide(numerator: int, denominator: int) -> float:
    """
    Avoid division by zero.
    """

    if denominator == 0:
        return 0.0

    return numerator / denominator


def calculate_metrics(counts: EvaluationCounts) -> dict:
    """
    Calculate detection and correction metrics.
    """

    precision = safe_divide(
        counts.tp,
        counts.tp + counts.fp
    )

    recall = safe_divide(
        counts.tp,
        counts.tp + counts.fn
    )

    f1_score = safe_divide(
        2 * counts.tp,
        2 * counts.tp + counts.fp + counts.fn
    )

    correction_accuracy = safe_divide(
        counts.correct_recommendations,
        counts.actual_errors
    )

    total_correct_tokens = counts.fp + counts.tn

    false_correction_rate = safe_divide(
        counts.false_corrections,
        total_correct_tokens
    )

    false_warning_rate = safe_divide(
        counts.false_warnings,
        total_correct_tokens
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "correction_accuracy": correction_accuracy,
        "false_correction_rate": false_correction_rate,
        "false_warning_rate": false_warning_rate,
        "unresolved_detections": counts.unresolved_detections,
        "tp": counts.tp,
        "fp": counts.fp,
        "fn": counts.fn,
        "tn": counts.tn
    }


def evaluate_token(
    is_actual_error: bool,
    is_flagged: bool,
    recommended: Optional[str] = None,
    expected: Optional[str] = None
) -> EvaluationCounts:
    """
    Evaluate one token occurrence.

    is_actual_error:
        Whether the labelled dataset identifies an error.

    is_flagged:
        Whether the system returned a detection record.

    recommended:
        Proposed correction, or None.

    expected:
        Expected corrected word for actual errors.
    """

    counts = EvaluationCounts()

    if is_actual_error:
        counts.actual_errors = 1

        if is_flagged:
            counts.tp = 1

            if recommended is None:
                counts.unresolved_detections = 1

            elif (
                expected is not None
                and recommended.casefold() == expected.casefold()
            ):
                counts.correct_recommendations = 1

        else:
            counts.fn = 1

    else:
        if is_flagged:
            counts.fp = 1

            if recommended is None:
                counts.false_warnings = 1
            else:
                counts.false_corrections = 1

        else:
            counts.tn = 1

    return counts


def combine_counts(
    total: EvaluationCounts,
    current: EvaluationCounts
) -> EvaluationCounts:
    """
    Add evaluation counts from individual tokens.
    """

    for field_name in total.__dataclass_fields__:
        setattr(
            total,
            field_name,
            getattr(total, field_name)
            + getattr(current, field_name)
        )

    return total
