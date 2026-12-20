import pytest

from evaluation.metrics import (
    EvaluationCounts,
    calculate_metrics,
    evaluate_token,
    combine_counts
)


def test_correct_detection_and_correction():

    result = evaluate_token(
        is_actual_error=True,
        is_flagged=True,
        recommended="learning",
        expected="learning"
    )

    assert result.tp == 1
    assert result.correct_recommendations == 1


def test_wrong_correction():

    result = evaluate_token(
        is_actual_error=True,
        is_flagged=True,
        recommended="leaning",
        expected="learning"
    )

    assert result.tp == 1
    assert result.correct_recommendations == 0


def test_unresolved_detection():

    result = evaluate_token(
        is_actual_error=True,
        is_flagged=True,
        recommended=None,
        expected="learning"
    )

    assert result.tp == 1
    assert result.unresolved_detections == 1


def test_missed_error():

    result = evaluate_token(
        is_actual_error=True,
        is_flagged=False,
        expected="learning"
    )

    assert result.fn == 1


def test_false_correction():

    result = evaluate_token(
        is_actual_error=False,
        is_flagged=True,
        recommended="massage"
    )

    assert result.fp == 1
    assert result.false_corrections == 1


def test_false_warning():

    result = evaluate_token(
        is_actual_error=False,
        is_flagged=True,
        recommended=None
    )

    assert result.fp == 1
    assert result.false_warnings == 1


def test_correct_word_preserved():

    result = evaluate_token(
        is_actual_error=False,
        is_flagged=False
    )

    assert result.tn == 1


def test_metric_calculations():

    counts = EvaluationCounts(
        tp=15,
        fp=4,
        fn=5,
        tn=76,
        actual_errors=20,
        correct_recommendations=12,
        unresolved_detections=2,
        false_corrections=3,
        false_warnings=1
    )

    metrics = calculate_metrics(counts)

    assert metrics["precision"] == pytest.approx(15 / 19)
    assert metrics["recall"] == pytest.approx(15 / 20)
    assert metrics["f1_score"] == pytest.approx(30 / 39)

    assert metrics["correction_accuracy"] == pytest.approx(
        12 / 20
    )

    assert metrics["false_correction_rate"] == pytest.approx(
        3 / 80
    )

    assert metrics["false_warning_rate"] == pytest.approx(
        1 / 80
    )


def test_combine_counts():

    total = EvaluationCounts()

    first = evaluate_token(
        is_actual_error=True,
        is_flagged=True,
        recommended="learning",
        expected="learning"
    )

    second = evaluate_token(
        is_actual_error=False,
        is_flagged=False
    )

    combine_counts(total, first)
    combine_counts(total, second)

    assert total.tp == 1
    assert total.tn == 1
    assert total.actual_errors == 1


def test_zero_denominators():

    metrics = calculate_metrics(
        EvaluationCounts()
    )

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1_score"] == 0.0
    assert metrics["correction_accuracy"] == 0.0
    assert metrics["false_correction_rate"] == 0.0

