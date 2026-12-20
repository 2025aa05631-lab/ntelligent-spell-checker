from dataclasses import dataclass
from typing import List

from spellchecker.preprocessing import tokenize_with_positions
from spellchecker.dictionary import WordDictionary
from spellchecker.candidate_generator import CandidateGenerator


@dataclass(frozen=True)
class BaselineSuggestion:
    word: str
    candidate: str
    edit_distance: int
    lexical_score: float
    token_index: int
    start: int
    end: int


class BaselineSpellChecker:

    def __init__(self, dictionary: WordDictionary):
        self.dictionary = dictionary
        self.generator = CandidateGenerator(dictionary)

    def calculate_lexical_score(
        self,
        original: str,
        candidate: str,
        edit_distance: int
    ) -> float:
        """
        Calculate lexical similarity using the
        classroom spell-checker scoring formula.
        """

        # Edit-distance contribution
        base_score = 1.0 / (edit_distance + 1)

        # Word-frequency contribution
        freq_score = (
            self.dictionary.get_frequency(candidate) / 100.0
        )

        # Length similarity
        len_diff = abs(len(original) - len(candidate))
        len_score = 1.0 / (len_diff + 1)

        # Unique-character overlap
        original_chars = set(original)
        candidate_chars = set(candidate)

        overlap = len(original_chars & candidate_chars)

        denominator = max(
            len(original_chars),
            len(candidate_chars),
            1
        )

        overlap_score = overlap / denominator

        return (
            base_score * 0.5
            + freq_score * 0.2
            + len_score * 0.2
            + overlap_score * 0.1
        )

    def check_text(
        self,
        text: str,
        max_distance: int = 2,
        top_k: int = 5
    ) -> List[BaselineSuggestion]:
        """
        Detect unknown words and return ranked suggestions.

        The original text is never modified.
        """

        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        tokens = tokenize_with_positions(text)
        suggestions = []

        for token in tokens:

            word = token.normalized

            # Conventional baseline:
            # valid dictionary words are not corrected.
            if self.dictionary.is_valid_word(word):
                continue

            candidates = self.generator.generate(
                word,
                max_distance=max_distance,
                strategy="nearest"
            )

            if not candidates:
                continue

            # Generate distance-1 candidates once.
            edit1_candidates = self.generator.edit_distance_1(word)

            ranked_candidates = []

            for candidate in candidates:

                distance = (
                    1 if candidate in edit1_candidates else 2
                )

                score = self.calculate_lexical_score(
                    word,
                    candidate,
                    distance
                )

                ranked_candidates.append(
                    BaselineSuggestion(
                        word=token.original,
                        candidate=candidate,
                        edit_distance=distance,
                        lexical_score=score,
                        token_index=token.index,
                        start=token.start,
                        end=token.end
                    )
                )

            # Higher scores first.
            # Alphabetical ordering resolves ties.
            ranked_candidates.sort(
                key=lambda item: (
                    -item.lexical_score,
                    item.candidate
                )
            )

            suggestions.extend(ranked_candidates[:top_k])

        return suggestions
