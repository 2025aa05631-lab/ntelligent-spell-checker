import logging
import pytest

from spellchecker.context_model import ContextModel


logger = logging.getLogger(__name__)


def test_ngram_counts():

    sentences = [
        "I want to learn Python",
        "I want to learn Java",
        "I want to learn Python",
        "I want to eat pizza"
    ]

    model = ContextModel()
    model.train(sentences)

    # Debug: Show training corpus
    logger.debug("===== TRAINING CORPUS =====")

    for index, sentence in enumerate(sentences, start=1):
        logger.debug("Sentence %d: %s", index, sentence)

    # Debug: Show vocabulary
    logger.debug("===== VOCABULARY =====")

    logger.debug(
        "Vocabulary size: %d",
        len(model.vocabulary)
    )

    logger.debug(
        "Vocabulary: %s",
        sorted(model.vocabulary)
    )

    # Debug: Show trigram counts
    logger.debug("===== TRIGRAM COUNTS =====")

    for trigram, count in sorted(model.trigram_counts.items()):
        logger.debug("%s : %d", trigram, count)

    # Debug: Show context counts
    logger.debug("===== CONTEXT COUNTS =====")

    for context, count in sorted(model.context_counts.items()):
        logger.debug("%s : %d", context, count)

    # Assertions
    assert model.get_ngram_count(
        ("want", "to", "learn")
    ) == 3

    assert model.get_ngram_count(
        ("want", "to", "eat")
    ) == 1

    assert model.get_context_count(
        ("want", "to")
    ) == 4

    assert len(model.vocabulary) == 8


def test_smoothed_probability():

    sentences = [
        "I want to learn Python",
        "I want to learn Java",
        "I want to learn Python",
        "I want to eat pizza"
    ]

    model = ContextModel()
    model.train(sentences)

    # Probability of an observed candidate
    p_learn = model.probability(
        ("want", "to"),
        "learn"
    )

    p_eat = model.probability(
        ("want", "to"),
        "eat"
    )

    # Probability of an unseen continuation
    p_java = model.probability(
        ("want", "to"),
        "java"
    )

    logger.debug("===== SMOOTHED PROBABILITIES =====")
    logger.debug("P(learn | want to) = %.4f", p_learn)
    logger.debug("P(eat | want to) = %.4f", p_eat)
    logger.debug("P(java | want to) = %.4f", p_java)

    assert p_learn == pytest.approx(4 / 12)
    assert p_eat == pytest.approx(2 / 12)
    assert p_java == pytest.approx(1 / 12)


def test_ngram_backoff():

    sentences = [
        "I want to learn Python",
        "I want to learn Java",
        "I want to learn Python",
        "I want to eat pizza"
    ]

    model = ContextModel()
    model.train(sentences)

    # Trigram: observed two-word context
    p_trigram = model.probability_with_backoff(
        ("want", "to"),
        "learn"
    )

    # Bigram: unseen two-word context, observed last word
    p_bigram = model.probability_with_backoff(
        ("decided", "to"),
        "learn"
    )

    # Unigram: no observed context
    p_unigram = model.probability_with_backoff(
        ("never", "before"),
        "learn"
    )

    logger.debug("===== N-GRAM BACKOFF =====")
    logger.debug("Trigram probability: %.4f", p_trigram)
    logger.debug("Bigram probability: %.4f", p_bigram)
    logger.debug("Unigram probability: %.4f", p_unigram)

    assert p_trigram == pytest.approx(4 / 12)
    assert p_bigram == pytest.approx(4 / 12)
    assert p_unigram == pytest.approx(4 / 28)


def test_contextual_candidate_scoring():

    sentences = [
        "I want to sleep now",
        "I want to sleep now",
        "I want to sleep now",
        "I want to eat pizza",
        "I want to learn Python"
    ]

    model = ContextModel()
    model.train(sentences)

    sentence = "I want to sleap now"

    sleep_score = model.score_candidate(
        sentence,
        word_index=3,
        candidate="sleep"
    )

    eat_score = model.score_candidate(
        sentence,
        word_index=3,
        candidate="eat"
    )

    logger.debug("===== CONTEXTUAL CANDIDATE SCORING =====")
    logger.debug("Sleep score: %.4f", sleep_score)
    logger.debug("Eat score: %.4f", eat_score)

    assert sleep_score > eat_score
    assert isinstance(sleep_score, float)
    assert isinstance(eat_score, float)


def test_context_tokenization_with_punctuation():
    model = ContextModel()

    assert model.tokenize("I want to sleep, now!") == [
        "i", "want", "to", "sleep", "now"
    ]


def test_context_scoring_with_punctuation():
    sentences = [
        "I want to sleep now.",
        "I want to sleep now.",
        "I want to eat pizza."
    ]

    model = ContextModel()
    model.train(sentences)

    score = model.score_candidate(
        "I want to sleap now!",
        word_index=3,
        candidate="sleep"
    )

    assert isinstance(score, float)
    assert score < 0


def test_context_evidence():

    model = ContextModel()

    model.train([
        "I received a message from my manager",
        "I received a message from my manager"
    ])

    assert model.has_context_evidence(
        "I received a message from my manager",
        word_index=3,
        candidate="message"
    )

    assert not model.has_context_evidence(
        "The computer is working",
        word_index=0,
        candidate="to"
    )

