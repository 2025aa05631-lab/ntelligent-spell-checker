import regex as re
from dataclasses import dataclass
from typing import List


# Match alphabetic words, including simple contractions."""
#WORD_PATTERN = re.compile(
#    r"[^\W\d_]+(?:['’][^\W\d_]+)*",
#    re.UNICODE
#)

WORD_PATTERN = re.compile(
    r"[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*"
)

@dataclass(frozen=True)
class Token:
    """
    Represents one word occurrence in the original text.
    """

    index: int
    original: str
    normalized: str
    start: int
    end: int


def normalize_word(word: str) -> str:
    """
    Normalize a word for dictionary and NLP comparisons.

    The original word remains unchanged elsewhere.
    """

    return word.casefold()


def tokenize_with_positions(text: str) -> List[Token]:
    """
    Extract word tokens while preserving their positions
    in the original text.

    Character offsets use Python slicing conventions:
    start inclusive, end exclusive.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    tokens = []

    for match in WORD_PATTERN.finditer(text):

        original = match.group()

        token = Token(
            index=len(tokens),
            original=original,
            normalized=normalize_word(original),
            start=match.start(),
            end=match.end()
        )

        tokens.append(token)

    return tokens


def normalized_words(text: str) -> List[str]:
    """
    Return normalized words without position information.

    Useful for training the N-gram context model.
    """

    return [
        token.normalized
        for token in tokenize_with_positions(text)
    ]

