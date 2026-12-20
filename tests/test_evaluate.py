import pytest

from evaluation.evaluate import (
    evaluate_case,
    evaluate_model,
    get_baseline_predictions
)

from spellchecker.dictionary import WordDictionary
from spellchecker.baseline import BaselineSpellChecker


def make_case(text, annotations, category="non_word"):

    return {
        "id": "test",
        "category": category,
        "input_text": text,
        "expected_text": text,
        "expected_errors": len(annotations),
        "error_annotations": annotations,
        "notes": ""
    }


def test_correct_prediction():

    row = make_case(
        "I am lerning Python",
        [{
            "token_index": 2,
            "original": "lerning",
            "expected": "learning"
        }]
    )

    predictions = {
        2: {
            "recommended": "learning",
            "error_type": "non_word"
        }
    }

    counts, details = evaluate_case(
        row,
        predictions
    )

    assert counts.tp == 1
    assert counts.correct_recommendations == 1


def test_unresolved_prediction():

    row = make_case(
        "I am lerning Python",
        [{
            "token_index": 2,
            "original": "lerning",
            "expected": "learning"
        }]
    )

    predictions = {
        2: {
            "recommended": None,
            "error_type": "unknown_no_candidate"
        }
    }

    counts, details = evaluate_case(
        row,
        predictions
    )

    assert counts.tp == 1
    assert counts.unresolved_detections == 1
    assert counts.correct_recommendations == 0


def test_false_correction():

    row = make_case(
        "I am learning Python",
        [],
        category="correct"
    )

    predictions = {
        2: {
            "recommended": "leaning",
            "error_type": "real_word"
        }
    }

    counts, details = evaluate_case(
        row,
        predictions
    )

    assert counts.fp == 1
    assert counts.false_corrections == 1


def test_repeated_error_occurrences():

    row = make_case(
        "Helo Helo",
        [
            {
                "token_index": 0,
                "original": "Helo",
                "expected": "Hello"
            },
            {
                "token_index": 1,
                "original": "Helo",
                "expected": "Hello"
            }
        ]
    )

    predictions = {
        0: {
            "recommended": "hello",
            "error_type": "non_word"
        }
    }

    counts, details = evaluate_case(
        row,
        predictions
    )

    assert counts.tp == 1
    assert counts.fn == 1


def test_evaluate_model():

    rows = [
        make_case(
            "I am lerning Python",
            [{
                "token_index": 2,
                "original": "lerning",
                "expected": "learning"
            }]
        ),
        make_case(
            "Python is useful",
            [],
            category="correct"
        )
    ]

    def fake_predictor(text):

        if "lerning" in text:
            return {
                2: {
                    "recommended": "learning",
                    "error_type": "non_word"
                }
            }

        return {}

    result = evaluate_model(
        rows,
        fake_predictor
    )

    assert result["counts"].tp == 1
    assert result["counts"].fp == 0
    assert result["counts"].fn == 0

    assert result["metrics"]["recall"] == 1.0


def test_baseline_adapter():

    dictionary = WordDictionary()

    dictionary.add_words([
        "hello",
        "world"
    ])

    baseline = BaselineSpellChecker(dictionary)

    predictions = get_baseline_predictions(
        baseline,
        "Helo world"
    )

    assert predictions[0]["recommended"] == "hello"

