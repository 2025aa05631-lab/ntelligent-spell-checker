from dataclasses import dataclass
from typing import List

from spellchecker.baseline import BaselineSpellChecker
from spellchecker.context_model import ContextModel
from spellchecker.preprocessing import normalized_words, normalize_word


@dataclass(frozen=True)
class RankedCandidate:
    candidate: str
    edit_distance: int
    lexical_score: float
    context_score: float
    normalized_lexical_score: float
    normalized_context_score: float
    final_score: float
    is_original: bool


class CandidateRanker:

    def __init__(
        self,
        baseline: BaselineSpellChecker,
        context_model: ContextModel,
        lexical_weight: float = 0.6,
        context_weight: float = 0.4
    ):
        if not (0 <= lexical_weight <= 1):
            raise ValueError("lexical_weight must be between 0 and 1")

        if not (0 <= context_weight <= 1):
            raise ValueError("context_weight must be between 0 and 1")

        if abs(lexical_weight + context_weight - 1.0) > 1e-9:
            raise ValueError("Ranking weights must sum to 1")

        self.baseline = baseline
        self.context_model = context_model

        self.lexical_weight = lexical_weight
        self.context_weight = context_weight

    @staticmethod
    def normalize_scores(scores):
        """
        Apply min-max normalization.

        When all scores are identical, return 0.5
        because the feature cannot distinguish candidates.
        """

        if not scores:
            return []

        minimum = min(scores)
        maximum = max(scores)

        if maximum == minimum:
            return [0.5] * len(scores)

        return [
            (score - minimum) / (maximum - minimum)
            for score in scores
        ]

    def rank(
        self,
        sentence: str,
        word_index: int,
        candidates: List[str]
    ) -> List[RankedCandidate]:
        """
        Rank candidates using lexical and contextual evidence.

        Does not modify the original sentence.
        """

        words = normalized_words(sentence)

        if not 0 <= word_index < len(words):
            raise IndexError("word_index is outside the sentence")

        original = words[word_index]

        # Normalize and remove duplicate candidates.
        unique_candidates = sorted({
            normalize_word(candidate)
            for candidate in candidates
            if candidate
        })

        if not unique_candidates:
            return []

        # Calculate one-edit candidates once.
        edit1_candidates = (
            self.baseline.generator.edit_distance_1(original)
        )

        candidate_data = []
        edit1_candidates = (
            self.baseline.generator.edit_distance_1(original)
        )

        edit2_candidates = None
        for candidate in unique_candidates:

            if candidate == original:
                distance = 0

            elif candidate in edit1_candidates:
                distance = 1

            else:
                if edit2_candidates is None:
                    edit2_candidates = (
                        self.baseline.generator.edit_distance_2(original)
                    )

                if candidate in edit2_candidates:
                    distance = 2
                else:
                    raise ValueError(
                        f"Candidate '{candidate}' is outside "
                        f"the supported edit distance"
                    )

            lexical_score = (
                self.baseline.calculate_lexical_score(
                    original,
                    candidate,
                    distance
                )
            )

            context_score = (
                self.context_model.score_candidate(
                    sentence,
                    word_index,
                    candidate
                )
            )

            candidate_data.append({
                "candidate": candidate,
                "distance": distance,
                "lexical": lexical_score,
                "context": context_score,
                "is_original": candidate == original
            })

        # Normalize lexical scores.
        lexical_scores = [
            item["lexical"]
            for item in candidate_data
        ]

        normalized_lexical = self.normalize_scores(
            lexical_scores
        )

        # Normalize contextual scores.
        context_scores = [
            item["context"]
            for item in candidate_data
        ]

        normalized_context = self.normalize_scores(
            context_scores
        )

        ranked = []

        for index, item in enumerate(candidate_data):
            ranked.append(
                RankedCandidate(
                    candidate=item["candidate"],
                    edit_distance=item["distance"],
                    lexical_score=item["lexical"],
                    context_score=item["context"],
                    normalized_lexical_score=normalized_lexical[index],
                    normalized_context_score=normalized_context[index],
                    final_score=(
                        self.lexical_weight * normalized_lexical[index] +
                        self.context_weight * normalized_context[index]
                    ),
                    is_original=item["is_original"]
                )
            )

        # Highest combined score first.
        # Alphabetical order resolves ties.
        ranked.sort(
            key=lambda item: (
                -item.final_score,
                item.candidate
            )
        )

        return ranked
