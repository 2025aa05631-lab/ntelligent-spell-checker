import logging

from spellchecker.dictionary import WordDictionary
from spellchecker.context_model import ContextModel
from spellchecker.correction_engine import CorrectionEngine


logger = logging.getLogger(__name__)


def create_engine():

    dictionary = WordDictionary()

    dictionary.add_words([
        "i", "want", "to", "sleep", "slap",
        "now", "eat", "pizza",
        "received", "a", "massage", "message",
        "from", "my", "manager"
    ])

    context_model = ContextModel()

    context_model.train([
        "I want to sleep now",
        "I want to sleep now",
        "I want to sleep now",
        "I want to eat pizza",
        "I received a message from my manager",
        "I received a message from my manager",
        "I received a message from my manager",
        "I received a massage yesterday"
    ])

    return CorrectionEngine(
        dictionary=dictionary,
        context_model=context_model,
        real_word_threshold=0.6
    )


def test_non_word_correction():

    engine = create_engine()

    results = engine.check_text(
        "I want to sleap now"
    )

    logger.debug("===== NON-WORD CORRECTION =====")

    for result in results:
        logger.debug(
            "%s -> %s (%s)",
            result.original,
            result.recommended,
            result.error_type
        )

    correction = next(
        item for item in results
        if item.original == "sleap"
    )

    assert correction.recommended == "sleep"
    assert correction.error_type == "non_word"


def test_real_word_correction():

    engine = create_engine()

    results = engine.check_text(
        "I received a massage from my manager"
    )

    correction = next(
        (
            item for item in results
            if item.original == "massage"
        ),
        None
    )

    assert correction is not None
    assert correction.recommended == "message"
    assert correction.error_type == "real_word"


def test_valid_sentence_preserved():

    engine = create_engine()

    results = engine.check_text(
        "I want to sleep now"
    )

    assert results == []


def test_empty_input():

    engine = create_engine()

    assert engine.check_text("") == []


def test_original_text_unchanged():

    engine = create_engine()

    text = "I want to sleap now"

    engine.check_text(text)

    assert text == "I want to sleap now"


def test_real_word_correction():

    engine = create_engine()

    text = "I received a massage from my manager"

    candidates = engine.baseline.generator.generate(
        "massage",
        max_distance=2,
        strategy="all"
    )

    logger.debug("===== REAL-WORD DEBUG =====")
    logger.debug("Candidates: %s", candidates)

    ranked = engine.ranker.rank(
        sentence=text,
        word_index=3,
        candidates=["massage"] + candidates
    )

    for item in ranked:
        logger.debug(
            "Candidate=%s | Distance=%d | "
            "Lexical=%.4f | Context=%.4f | "
            "Final=%.4f | Original=%s",
            item.candidate,
            item.edit_distance,
            item.lexical_score,
            item.context_score,
            item.final_score,
            item.is_original
        )

    original = next(
        item for item in ranked
        if item.is_original
    )

    message = next(
        (
            item for item in ranked
            if item.candidate == "message"
        ),
        None
    )

    assert message is not None

    improvement = (
        message.context_score
        - original.context_score
    )

    logger.debug(
        "Context improvement: %.4f",
        improvement
    )

    results = engine.check_text(text)

    correction = next(
        (
            item for item in results
            if item.original == "massage"
        ),
        None
    )

    assert correction is not None
    assert correction.recommended == "message"
    assert correction.error_type == "real_word"


def test_real_word_preserved_when_threshold_not_met():

    engine = create_engine()

    engine.real_word_threshold = 1.0

    results = engine.check_text(
        "I received a massage from my manager"
    )

    correction = next(
        (
            item for item in results
            if item.original == "massage"
        ),
        None
    )

    assert correction is None


def test_unknown_word_without_candidate():

    engine = create_engine()

    results = engine.check_text("fsdfsadf")

    assert len(results) == 1

    result = results[0]

    assert result.original == "fsdfsadf"
    assert result.error_type == "unknown_no_candidate"
    assert result.recommended is None
    assert result.alternatives == []


def test_no_real_word_correction_without_evidence():

    engine = create_engine()

    # Ensure the original word is recognized.
    # This forces the real-word correction path.
    engine.dictionary.add_words(["the"])

    assert engine.dictionary.is_valid_word("the")

    results = engine.check_text(
        "The computer is working"
    )

    incorrect_corrections = [
        item
        for item in results
        if item.original.casefold() == "the"
        and item.recommended == "to"
    ]

    assert incorrect_corrections == [], (
        f"Unexpected correction: {incorrect_corrections}"
    )
