from dataclasses import dataclass
from typing import List, Optional

from spellchecker.preprocessing import tokenize_with_positions
from spellchecker.dictionary import WordDictionary
from spellchecker.context_model import ContextModel
from spellchecker.baseline import BaselineSpellChecker
from spellchecker.ranking import CandidateRanker, RankedCandidate


@dataclass(frozen=True)
class CorrectionSuggestion:
    original: str
    token_index: int
    start: int
    end: int
    error_type: str
    recommended: Optional[str]
    alternatives: List[RankedCandidate]
    context_improvement: Optional[float]
    explanation: str


class CorrectionEngine:
    """
    Coordinates candidate generation, contextual ranking,
    and conservative correction recommendations.

    Does not modify the original text.
    """

    def __init__(
        self,
        dictionary: WordDictionary,
        context_model: ContextModel,
        real_word_threshold: float = 1.0,
        max_distance: int = 2,
        top_k: int = 5
    ):
        if real_word_threshold < 0:
            raise ValueError(
                "real_word_threshold must be >= 0"
            )

        if max_distance not in (1, 2):
            raise ValueError(
                "max_distance must be 1 or 2"
            )

        if top_k < 1:
            raise ValueError(
                "top_k must be >= 1"
            )

        self.dictionary = dictionary
        self.context_model = context_model

        self.real_word_threshold = real_word_threshold
        self.max_distance = max_distance
        self.top_k = top_k

        self.baseline = BaselineSpellChecker(dictionary)

        self.ranker = CandidateRanker(
            baseline=self.baseline,
            context_model=context_model,
            lexical_weight=0.6,
            context_weight=0.4
        )

    def check_text(self, text: str) -> List[CorrectionSuggestion]:
        """
        Analyze each word occurrence and return suggestions.
        """

        tokens = tokenize_with_positions(text)
        results = []

        for token in tokens:

            original = token.normalized
            is_valid = self.dictionary.is_valid_word(original)

            # Candidate generation uses existing dictionary only.
            candidates = self.baseline.generator.generate(
                original,
                max_distance=self.max_distance,
                strategy="all" if is_valid else "nearest"
            )

            # Valid words must be compared against themselves.
            if is_valid:
                candidates = [original] + candidates

            #if not candidates:
            #    continue

            if not candidates:
                if not is_valid:
                    results.append(
                        CorrectionSuggestion(
                            original=token.original,
                            token_index=token.index,
                            start=token.start,
                            end=token.end,
                            error_type="unknown_no_candidate",
                            recommended=None,
                            alternatives=[],
                            context_improvement=None,
                            explanation=(
                                f"'{token.original}' is not recognized "
                                "by the dictionary. No suitable correction "
                                "was found within the configured edit distance. "
                                "The original word has been preserved."
                            )
                        )
                    )

                continue

            ranked = self.ranker.rank(
                sentence=text,
                word_index=token.index,
                candidates=candidates
            )

            if not ranked:
                continue

            best = ranked[0]

            recommended = None
            improvement = None

            if not is_valid:
                # Unknown word: recommend the highest-ranked
                # dictionary-valid candidate.
                recommended = best.candidate

                explanation = (
                    f"'{token.original}' is not in the dictionary. "
                    f"'{recommended}' is suggested using spelling "
                    f"similarity and sentence context."
                )

                error_type = "non_word"

            else:
                # Real-word correction:
                # Compare alternative candidates against the original.

                original_result = next(
                    item for item in ranked
                    if item.is_original
                )

                # Exclude the original word.
                alternative_candidates = [
                    item for item in ranked
                    if not item.is_original
                ]

                if not alternative_candidates:
                    continue

                # Select the alternative with the strongest
                # raw contextual evidence.
                best_alternative = max(
                    alternative_candidates,
                    key=lambda item: item.context_score
                )

                improvement = (
                    best_alternative.context_score
                    - original_result.context_score
                )

                #if improvement >= self.real_word_threshold:
                has_evidence = self.context_model.has_context_evidence(
                    sentence=text,
                    word_index=token.index,
                    candidate=best_alternative.candidate
                )

                if (
                    has_evidence
                    and best_alternative.edit_distance == 1
                    and improvement >= self.real_word_threshold
                ):
                    recommended = best_alternative.candidate

                    explanation = (
                        f"'{token.original}' is a valid word, but "
                        f"'{recommended}' has stronger contextual evidence. "
                        f"Context improvement: {improvement:.4f}."
                    )

                    error_type = "real_word"

                else:
                    # Insufficient evidence: preserve original word.
                    continue

            # Exclude the unchanged original from suggestions.
            alternatives = [
                item
                for item in ranked
                if not item.is_original
            ][:self.top_k]

            results.append(
                CorrectionSuggestion(
                    original=token.original,
                    token_index=token.index,
                    start=token.start,
                    end=token.end,
                    error_type=error_type,
                    recommended=recommended,
                    alternatives=alternatives,
                    context_improvement=improvement,
                    explanation=explanation
                )
            )

        return results

