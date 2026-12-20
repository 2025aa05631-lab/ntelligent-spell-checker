import logging

from spellchecker.preprocessing import (
    tokenize_with_positions,
    normalized_words,
    normalize_word
)

logger = logging.getLogger(__name__)


def test_token_positions():

    text = "Helo, world! Helo again."

    tokens = tokenize_with_positions(text)

    logger.debug("===== TOKEN POSITIONS =====")

    for token in tokens:
        logger.debug(
            "Index=%d Original=%s Normalized=%s Start=%d End=%d",
            token.index,
            token.original,
            token.normalized,
            token.start,
            token.end
        )

    assert len(tokens) == 4

    assert [token.normalized for token in tokens] == [
        "helo", "world", "helo", "again"
    ]

    assert [(token.start, token.end) for token in tokens] == [
        (0, 4),
        (6, 11),
        (13, 17),
        (18, 23)
    ]

    # Verify offsets reconstruct the original words.
    for token in tokens:
        assert text[token.start:token.end] == token.original


def test_capitalization():

    assert normalize_word("PYTHON") == "python"
    assert normalize_word("Python") == "python"
    assert normalize_word("python") == "python"


def test_contractions():

    text = "I don't know why we're late."

    assert normalized_words(text) == [
        "i", "don't", "know", "why", "we're", "late"
    ]


def test_repeated_words():

    text = "Helo Helo"

    tokens = tokenize_with_positions(text)

    assert len(tokens) == 2

    assert tokens[0].start == 0
    assert tokens[1].start == 5


def test_empty_input():

    assert tokenize_with_positions("") == []
    assert normalized_words("") == []


def test_hindi_tokenization_debug():
    import logging

    logger = logging.getLogger(__name__)

    sentences = [
        "मुझे हिंदी सीखना पसंद है।",
        "मैं Python सीख रहा हूँ।"
    ]

    for sentence in sentences:
        tokens = tokenize_with_positions(sentence)

        logger.debug("Sentence: %s", sentence)

        for token in tokens:
            logger.debug(
                "Index=%d Word=%s Start=%d End=%d",
                token.index,
                token.original,
                token.start,
                token.end
            )


def test_hindi_tokenization():

    text = "मुझे हिंदी सीखना पसंद है।"

    tokens = tokenize_with_positions(text)

    assert [token.original for token in tokens] == [
        "मुझे",
        "हिंदी",
        "सीखना",
        "पसंद",
        "है"
    ]

    for token in tokens:
        assert text[token.start:token.end] == token.original


def test_code_mixed_tokenization():

    text = "मैं Python सीख रहा हूँ।"

    tokens = tokenize_with_positions(text)

    assert [token.original for token in tokens] == [
        "मैं",
        "Python",
        "सीख",
        "रहा",
        "हूँ"
    ]

    for token in tokens:
        assert text[token.start:token.end] == token.original

