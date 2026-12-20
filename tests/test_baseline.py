import logging
import pytest

from spellchecker.dictionary import WordDictionary
from spellchecker.baseline import BaselineSpellChecker


logger = logging.getLogger(__name__)


def create_baseline():
    dictionary = WordDictionary()
    dictionary.load_words("data/vocabulary.txt")
    return BaselineSpellChecker(dictionary)


def test_lexical_score():

    baseline = create_baseline()

    score = baseline.calculate_lexical_score(
        "programing",
        "programming",
        edit_distance=1
    )

    logger.debug("Lexical score: %.4f", score)

    assert score == pytest.approx(0.452)


def test_baseline_correction():

    baseline = create_baseline()

    suggestions = baseline.check_text(
        "I love programing in Python."
    )

    programming = [
        item
        for item in suggestions
        if item.word == "programing"
        and item.candidate == "programming"
    ]

    assert len(programming) == 1

    suggestion = programming[0]

    assert suggestion.edit_distance == 1
    assert suggestion.lexical_score == pytest.approx(0.452)

    logger.debug(
        "Correction: %s -> %s",
        suggestion.word,
        suggestion.candidate
    )


def test_valid_word_preserved():

    baseline = create_baseline()

    suggestions = baseline.check_text("Python")

    assert suggestions == []


def test_repeated_word_positions():

    baseline = create_baseline()

    suggestions = baseline.check_text(
        "programing programing"
    )

    programming = [
        item
        for item in suggestions
        if item.candidate == "programming"
    ]

    assert len(programming) == 2

    assert programming[0].start == 0
    assert programming[0].end == 10

    assert programming[1].start == 11
    assert programming[1].end == 21


def test_empty_input():

    baseline = create_baseline()

    assert baseline.check_text("") == []


def test_invalid_top_k():

    baseline = create_baseline()

    with pytest.raises(ValueError):
        baseline.check_text(
            "programing",
            top_k=0
        )

