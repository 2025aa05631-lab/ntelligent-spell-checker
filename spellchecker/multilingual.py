import unicodedata
import regex
from enum import Enum
from pathlib import Path

from spellchecker.preprocessing import normalize_word

from dataclasses import dataclass
from typing import Optional

from spellchecker.preprocessing import tokenize_with_positions
from spellchecker.correction_engine import (
    CorrectionEngine,
    CorrectionSuggestion
)

class ScriptType(str, Enum):
    LATIN = "latin"
    DEVANAGARI = "devanagari"
    MIXED = "mixed"
    OTHER = "other"
    NEUTRAL = "neutral"

def detect_script(text: str) -> str:
    """
    Detect the writing script used in a word.

    Supported:
        Latin
        Devanagari
        Mixed
        Other
        Neutral

    This identifies scripts, not languages.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    scripts = set()

    for char in text:

        category = unicodedata.category(char)

        # Ignore digits, punctuation and whitespace.
        if category[0] not in ("L", "M"):
            continue

        codepoint = ord(char)

        # Devanagari Unicode block
        if 0x0900 <= codepoint <= 0x097F:
            scripts.add(ScriptType.DEVANAGARI)

        # Latin script, including common extended Latin blocks
        elif (
            0x0041 <= codepoint <= 0x005A
            or 0x0061 <= codepoint <= 0x007A
            or 0x00C0 <= codepoint <= 0x024F
        ):
            scripts.add(ScriptType.LATIN)

        else:
            scripts.add(ScriptType.OTHER)

    if not scripts:
        return ScriptType.NEUTRAL.value

    if len(scripts) > 1:
        return ScriptType.MIXED.value

    return next(iter(scripts)).value

def is_hindi_script(text: str) -> bool:
    """
    Return True when the text contains
    only Devanagari letters and marks.
    """

    return detect_script(text) == ScriptType.DEVANAGARI.value

def is_latin_script(text: str) -> bool:
    """
    Return True when the text contains
    only Latin letters and marks.
    """

    return detect_script(text) == ScriptType.LATIN.value

class HindiVocabulary:
    """
    Manage a separate, trusted Hindi vocabulary.
    """

    def __init__(self):
        self.words = set()

    def load_words(self, file_path: str):
        path = Path(file_path)

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                word = normalize_word(line.strip())

                if word and is_hindi_script(word):
                    self.words.add(word)

    def is_valid_word(self, word: str) -> bool:
        normalized = normalize_word(word)

        return normalized in self.words

    def vocabulary_size(self) -> int:
        return len(self.words)

class HindiCandidateGenerator:
    """
    Generate Hindi spelling candidates by comparing
    Unicode grapheme clusters against trusted vocabulary.

    Supports:
        - Insertion
        - Deletion
        - Replacement
        - Adjacent transposition

    Uses a restricted Damerau-Levenshtein-style distance.
    """

    def __init__(self, vocabulary: HindiVocabulary):
        self.vocabulary = vocabulary

    @staticmethod
    def graphemes(word: str) -> list[str]:
        """
        Split a word into Unicode grapheme clusters.
        """
        normalized = unicodedata.normalize("NFC", word)
        return regex.findall(r"\X", normalized)

    @classmethod
    def edit_distance(cls, word1: str, word2: str) -> int:
        """
        Calculate optimal-string-alignment edit distance
        over grapheme clusters.

        Adjacent transposition costs one operation.
        """

        a = cls.graphemes(word1)
        b = cls.graphemes(word2)

        m = len(a)
        n = len(b)

        dp = [
            [0] * (n + 1)
            for _ in range(m + 1)
        ]

        for i in range(m + 1):
            dp[i][0] = i

        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):

                substitution_cost = (
                    0 if a[i - 1] == b[j - 1] else 1
                )

                dp[i][j] = min(
                    dp[i - 1][j] + 1,                    # Deletion
                    dp[i][j - 1] + 1,                    # Insertion
                    dp[i - 1][j - 1] + substitution_cost # Substitution
                )

                # Adjacent transposition
                if (
                    i > 1
                    and j > 1
                    and a[i - 1] == b[j - 2]
                    and a[i - 2] == b[j - 1]
                ):
                    dp[i][j] = min(
                        dp[i][j],
                        dp[i - 2][j - 2] + 1
                    )

        return dp[m][n]

    def generate(
        self,
        word: str,
        max_distance: int = 2,
        top_k: int = 5
    ) -> list[str]:
        """
        Return trusted Hindi vocabulary candidates.

        Candidates are sorted by:
            1. Minimum edit distance
            2. Alphabetical order

        Correctly recognized words are preserved.
        """

        if max_distance not in (1, 2):
            raise ValueError(
                "max_distance must be 1 or 2"
            )

        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        if not isinstance(word, str):
            raise TypeError("word must be a string")

        word = unicodedata.normalize("NFC", word)

        # Do not apply Hindi correction to other scripts.
        if not is_hindi_script(word):
            return []

        # Already recognized: no correction required.
        if self.vocabulary.is_valid_word(word):
            return []

        candidates = []

        for candidate in self.vocabulary.words:

            distance = self.edit_distance(
                word,
                candidate
            )

            if 1 <= distance <= max_distance:
                candidates.append(
                    (candidate, distance)
                )

        candidates.sort(
            key=lambda item: (
                item[1],
                item[0]
            )
        )

        return [
            candidate
            for candidate, distance in candidates[:top_k]
        ]

class MultilingualCorrectionEngine:
    """
    Coordinates English and Hindi spelling correction.

    Latin tokens:
        Existing English correction engine.

    Devanagari tokens:
        Hindi vocabulary and candidate generator.

    Other scripts:
        Preserved without modification.
    """

    def __init__(
        self,
        english_engine: CorrectionEngine,
        hindi_vocabulary: HindiVocabulary,
        max_distance: int = 2,
        top_k: int = 5
    ):
        if max_distance not in (1, 2):
            raise ValueError("max_distance must be 1 or 2")

        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        self.english_engine = english_engine
        self.hindi_vocabulary = hindi_vocabulary

        self.hindi_generator = HindiCandidateGenerator(
            hindi_vocabulary
        )

        self.max_distance = max_distance
        self.top_k = top_k

    def check_text(self, text: str) -> list[CorrectionSuggestion]:
        """
        Return spelling suggestions without changing the text.

        All token indices and character offsets refer to
        the original complete sentence.
        """

        tokens = tokenize_with_positions(text)
        results = []

        # Run the English engine only on Latin-script tokens.
        # Keep a mapping back to the original token indices.
        latin_tokens = [
            token for token in tokens
            if detect_script(token.original) == "latin"
        ]

        if latin_tokens:
            latin_text = " ".join(
                token.original for token in latin_tokens
            )

            english_results = self.english_engine.check_text(
                latin_text
            )

            for result in english_results:
                if not 0 <= result.token_index < len(latin_tokens):
                    continue

                original_token = latin_tokens[result.token_index]

                results.append(
                    CorrectionSuggestion(
                        original=original_token.original,
                        token_index=original_token.index,
                        start=original_token.start,
                        end=original_token.end,
                        error_type=result.error_type,
                        recommended=result.recommended,
                        alternatives=result.alternatives,
                        context_improvement=result.context_improvement,
                        explanation=result.explanation
                    )
                )

        # Process Hindi tokens separately.
        for token in tokens:

            if detect_script(token.original) != "devanagari":
                continue

            word = token.normalized

            if self.hindi_vocabulary.is_valid_word(word):
                continue

            candidates = self.hindi_generator.generate(
                word,
                max_distance=self.max_distance,
                top_k=self.top_k
            )

            if candidates:
                recommended = candidates[0]

                explanation = (
                    f"'{token.original}' is not recognized "
                    f"in the Hindi vocabulary. "
                    f"'{recommended}' is suggested using "
                    "Unicode grapheme-based edit distance."
                )

                error_type = "hindi_non_word"

            else:
                recommended = None

                explanation = (
                    f"'{token.original}' is not recognized "
                    "in the Hindi vocabulary. "
                    "No suitable correction was found."
                )

                error_type = "unknown_no_candidate"

            results.append(
                CorrectionSuggestion(
                    original=token.original,
                    token_index=token.index,
                    start=token.start,
                    end=token.end,
                    error_type=error_type,
                    recommended=recommended,
                    alternatives=[],
                    context_improvement=None,
                    explanation=explanation
                )
            )

        results.sort(key=lambda item: item.start)

        return results

