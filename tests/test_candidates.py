import logging
import pytest

from spellchecker.dictionary import WordDictionary
from spellchecker.candidate_generator import CandidateGenerator


logger = logging.getLogger(__name__)


def create_generator():
    dictionary = WordDictionary()
    dictionary.load_words("data/vocabulary.txt")
    return CandidateGenerator(dictionary)


def test_edit_distance_1():

    generator = create_generator()

    candidates = generator.edit_distance_1("cat")

    logger.debug(
        "Edit distance 1 candidate count: %d",
        len(candidates)
    )

    assert "cart" in candidates
    assert "at" in candidates
    assert "can" in candidates
    assert "act" in candidates

    assert "cat" not in candidates


def test_candidate_generation():

    generator = create_generator()

    candidates = generator.generate("programing")

    logger.debug(
        "Candidates for programing: %s",
        candidates
    )

    assert "programming" in candidates


def test_unknown_word_not_added():

    generator = create_generator()

    generator.generate("pytorn")

    assert not generator.dictionary.is_valid_word("pytorn")


def test_invalid_distance():

    generator = create_generator()

    try:
        generator.generate("helo", max_distance=3)
        assert False, "Expected ValueError"
    except ValueError:
        pass


# Nearest Strategy
def test_nearest_strategy():

    generator = create_generator()

    candidates = generator.generate(
        "programing",
        max_distance=2,
        strategy="nearest"
    )

    logger.debug(
        "Nearest candidates: %s",
        candidates
    )

    assert "programming" in candidates
    assert "program" not in candidates


# All Strategy
def test_all_strategy():

    dictionary = WordDictionary()

    dictionary.add_words([
        "cat",
        "bat",
        "boat"
    ])

    generator = CandidateGenerator(dictionary)

    nearest = generator.generate(
        "cat",
        strategy="nearest"
    )

    all_candidates = generator.generate(
        "cat",
        strategy="all"
    )

    logger.debug("Nearest: %s", nearest)
    logger.debug("All: %s", all_candidates)

    assert "bat" in nearest
    assert "boat" not in nearest

    assert "bat" in all_candidates
    assert "boat" in all_candidates


# All Strategy with max_distance=1
def test_all_strategy_distance_one():

    dictionary = WordDictionary()
    dictionary.add_words(["cat", "bat", "boat"])

    generator = CandidateGenerator(dictionary)

    candidates = generator.generate(
        "cat",
        max_distance=1,
        strategy="all"
    )

    assert "bat" in candidates
    assert "boat" not in candidates


# Invalid strategy
def test_invalid_strategy():

    generator = create_generator()

    with pytest.raises(ValueError):
        generator.generate(
            "programing",
            strategy="unknown"
        )

