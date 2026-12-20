import logging
import pytest

from spellchecker.dictionary import WordDictionary
from spellchecker.baseline import BaselineSpellChecker
from spellchecker.context_model import ContextModel
from spellchecker.ranking import CandidateRanker

logger = logging.getLogger(__name__)


def create_ranker():

    dictionary = WordDictionary()

    dictionary.add_words([
        "i", "want", "to",
        "sleep", "eat", "now", "pizza"
    ])

    baseline = BaselineSpellChecker(dictionary)

    context_model = ContextModel()

    context_model.train([
        "I want to sleep now",
        "I want to sleep now",
        "I want to sleep now",
        "I want to eat pizza"
    ])

    return CandidateRanker(
        baseline=baseline,
        context_model=context_model,
        lexical_weight=0.6,
        context_weight=0.4
    )


def test_score_normalization():

    scores = CandidateRanker.normalize_scores(
        [-1.1757, -2.1242]
    )

    assert scores == pytest.approx([1.0, 0.0])


def test_equal_score_normalization():

    scores = CandidateRanker.normalize_scores(
        [0.5, 0.5]
    )

    assert scores == [0.5, 0.5]


def test_contextual_ranking():

    ranker = create_ranker()

    results = ranker.rank(
        sentence="I want to sleap now",
        word_index=3,
        candidates=["sleep", "slap"]
    )

    logger.debug("===== CANDIDATE RANKING =====")

    for result in results:
        logger.debug(
            "%s | distance=%d | lexical=%.4f | "
            "context=%.4f | normalized_context=%.4f | final=%.4f",
            result.candidate,
            result.edit_distance,
            result.lexical_score,
            result.context_score,
            result.normalized_context_score,
            result.final_score
        )

    assert len(results) == 2
    assert results[0].candidate == "sleep"
    assert results[0].final_score > results[1].final_score


def test_original_candidate():

    ranker = create_ranker()

    results = ranker.rank(
        sentence="I want to sleep now",
        word_index=3,
        candidates=["sleep", "slap"]
    )

    original = next(
        item for item in results
        if item.candidate == "sleep"
    )

    assert original.is_original is True
    assert original.edit_distance == 0


def test_invalid_weights():

    with pytest.raises(ValueError):
        CandidateRanker(
            baseline=None,
            context_model=None,
            lexical_weight=0.8,
            context_weight=0.5
        )


def test_empty_candidates():

    ranker = create_ranker()

    assert ranker.rank(
        "I want to sleap now",
        word_index=3,
        candidates=[]
    ) == []


def test_candidate_outside_edit_distance():

    ranker = create_ranker()

    with pytest.raises(
        ValueError,
        match="outside the supported edit distance"
    ):
        ranker.rank(
            sentence="I want to sleap now",
            word_index=3,
            candidates=["sleep", "elephant"]
        )

