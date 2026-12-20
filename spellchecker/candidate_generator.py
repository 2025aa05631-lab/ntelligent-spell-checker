import string

from spellchecker.preprocessing import normalize_word
from spellchecker.dictionary import WordDictionary


class CandidateGenerator:

    def __init__(self, dictionary: WordDictionary):
        self.dictionary = dictionary

    def edit_distance_1(self, word: str) -> set[str]:
        """
        Generate unique strings reachable by one edit:
        deletion, transposition, replacement, insertion.
        """

        word = normalize_word(word)
        letters = string.ascii_lowercase

        splits = [
            (word[:i], word[i:])
            for i in range(len(word) + 1)
        ]

        deletes = [
            L + R[1:]
            for L, R in splits
            if R
        ]

        transposes = [
            L + R[1] + R[0] + R[2:]
            for L, R in splits
            if len(R) > 1
        ]

        replaces = [
            L + c + R[1:]
            for L, R in splits
            if R
            for c in letters
        ]

        inserts = [
            L + c + R
            for L, R in splits
            for c in letters
        ]

        candidates = set(
            deletes + transposes + replaces + inserts
        )

        # Exclude the unchanged input word.
        candidates.discard(word)

        return candidates

    def edit_distance_2(self, word: str) -> set[str]:
        """
        Generate strings reachable through two editing steps.
        """

        word = normalize_word(word)

        candidates = {
            e2
            for e1 in self.edit_distance_1(word)
            for e2 in self.edit_distance_1(e1)
        }

        candidates.discard(word)

        return candidates

    def generate(
        self,
        word: str,
        max_distance: int = 2,
        strategy: str = "nearest"
    ) -> list[str]:
        """
        Generate dictionary-valid correction candidates.

        Strategies:
            nearest:
                Prefer distance-1 candidates.
                Search distance 2 only if distance 1
                produces no valid dictionary candidates.

            all:
                Collect candidates from both distances,
                subject to max_distance.

        Returns:
            Sorted list of unique dictionary-valid words.
        """

        # Validate configuration first.
        if max_distance not in (1, 2):
            raise ValueError("max_distance must be 1 or 2")

        if strategy not in ("nearest", "all"):
            raise ValueError(
                "strategy must be 'nearest' or 'all'"
            )

        word = normalize_word(word)

        # Stage 1: Generate edit-distance-1 candidates.
        edit1 = self.edit_distance_1(word)

        valid_edit1 = {
            candidate
            for candidate in edit1
            if self.dictionary.is_valid_word(candidate)
            and candidate != word
        }

        # Only one edit distance was requested.
        if max_distance == 1:
            return sorted(valid_edit1)

        # Conventional baseline:
        # stop if distance-1 candidates are available.
        if strategy == "nearest" and valid_edit1:
            return sorted(valid_edit1)

        # Stage 2: Generate edit-distance-2 candidates.
        edit2 = self.edit_distance_2(word)

        valid_edit2 = {
            candidate
            for candidate in edit2
            if self.dictionary.is_valid_word(candidate)
            and candidate != word
        }

        # Intelligent strategy:
        # combine candidates from both distances.
        if strategy == "all":
            return sorted(valid_edit1 | valid_edit2)

        # Nearest strategy reaches here only when
        # distance 1 produced no valid candidates.
        return sorted(valid_edit2)

