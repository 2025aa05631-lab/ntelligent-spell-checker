import pytest
from app import build_engine

from spellchecker.multilingual import (
    detect_script,
    is_hindi_script,
    is_latin_script
)

from spellchecker.multilingual import (
    MultilingualCorrectionEngine,
    HindiVocabulary
)

@pytest.mark.parametrize(
    "text,expected",
    [
        ("Python", "latin"),
        ("hello", "latin"),
        ("हिंदी", "devanagari"),
        ("नमस्ते", "devanagari"),
        ("Pythonहिंदी", "mixed"),
        ("123", "neutral"),
        ("hello!", "latin"),
        ("नमस्ते!", "devanagari"),
        ("こんにちは", "other"),
        ("", "neutral"),
    ]
)
def test_script_detection(text, expected):
    assert detect_script(text) == expected

def test_hindi_script():
    assert is_hindi_script("हिंदी")
    assert not is_hindi_script("Python")

def test_latin_script():
    assert is_latin_script("Python")
    assert not is_latin_script("हिंदी")

def test_invalid_input():
    with pytest.raises(TypeError):
        detect_script(None)

from spellchecker.multilingual import HindiVocabulary

def test_hindi_vocabulary_loading():

    vocabulary = HindiVocabulary()

    vocabulary.load_words("data/hindi_vocabulary.txt")

    assert vocabulary.is_valid_word("हिंदी")
    assert vocabulary.is_valid_word("किताब")
    assert vocabulary.is_valid_word("स्कूल")

    assert not vocabulary.is_valid_word("Python")
    assert not vocabulary.is_valid_word("हिदी")

    assert vocabulary.vocabulary_size() == 26

def test_hindi_vocabulary_rejects_latin(tmp_path):

    file_path = tmp_path / "hindi_words.txt"

    file_path.write_text(
        "हिंदी\nPython\nकिताब\n",
        encoding="utf-8"
    )

    vocabulary = HindiVocabulary()
    vocabulary.load_words(file_path)

    assert vocabulary.vocabulary_size() == 2
    assert not vocabulary.is_valid_word("Python")

from spellchecker.multilingual import HindiCandidateGenerator

def create_hindi_generator():
    vocabulary = HindiVocabulary()
    vocabulary.load_words("data/hindi_vocabulary.txt")

    return HindiCandidateGenerator(vocabulary)

@pytest.mark.parametrize(
    "incorrect,expected",
    [
        ("हिदी", "हिंदी"),
        ("कितब", "किताब"),
        ("मौसम", "मौसम"),
        ("सकूल", "स्कूल"),
        ("पढाई", "पढ़ाई"),
    ]
)
def test_hindi_candidate_generation(incorrect, expected):

    generator = create_hindi_generator()

    candidates = generator.generate(
        incorrect,
        max_distance=2
    )

    assert expected in candidates

def test_hindi_valid_word_preserved():

    generator = create_hindi_generator()

    assert generator.generate("हिंदी") == []

def test_hindi_rejects_latin():

    generator = create_hindi_generator()

    assert generator.generate("Python") == []

def test_hindi_unknown_word():

    generator = create_hindi_generator()

    assert generator.generate(
        "अज्ञातअक्षरसमूह",
        max_distance=1
    ) == []

def test_hindi_invalid_distance():

    generator = create_hindi_generator()

    with pytest.raises(ValueError):
        generator.generate(
            "हिंदी",
            max_distance=3
        )

def test_hindi_invalid_top_k():

    generator = create_hindi_generator()

    with pytest.raises(ValueError):
        generator.generate(
            "हिंदी",
            top_k=0
        )

def test_hindi_grapheme_distance():

    generator = create_hindi_generator()

    assert generator.edit_distance(
        "हिंदी",
        "हिंदी"
    ) == 0

    assert generator.edit_distance(
        "केतब",
        "किताब"
    ) >= 1

def create_multilingual_engine():

    english_engine = build_engine()

    hindi_vocabulary = HindiVocabulary()
    hindi_vocabulary.load_words(
        "data/hindi_vocabulary.txt"
    )

    return MultilingualCorrectionEngine(
        english_engine=english_engine,
        hindi_vocabulary=hindi_vocabulary
    )

def test_multilingual_hindi_correction():

    engine = create_multilingual_engine()

    results = engine.check_text(
        "मुझे हिदी सीखना पसंद है।"
    )

    correction = next(
        item for item in results
        if item.original == "हिदी"
    )

    assert correction.recommended == "हिंदी"
    assert correction.error_type == "hindi_non_word"

def test_multilingual_english_correction():

    engine = create_multilingual_engine()

    results = engine.check_text(
        "मैं Pythn सीख रहा हूँ।"
    )

    correction = next(
        item for item in results
        if item.original == "Pythn"
    )

    assert correction.recommended == "python"

def test_multilingual_valid_hindi():

    engine = create_multilingual_engine()

    results = engine.check_text(
        "मुझे हिंदी सीखना पसंद है।"
    )

    assert results == []

def test_multilingual_positions():

    engine = create_multilingual_engine()

    text = "मैं Pythn सीख रहा हूँ।"

    results = engine.check_text(text)

    for result in results:
        assert text[result.start:result.end] == result.original

def test_multilingual_unknown_hindi():

    engine = create_multilingual_engine()

    results = engine.check_text(
        "अज्ञातअक्षरसमूह"
    )

    assert len(results) == 1
    assert results[0].recommended is None
    assert results[0].error_type == "unknown_no_candidate"

def test_hindi_conjunction_preserved():
    vocabulary = HindiVocabulary()
    vocabulary.load_words("data/hindi_vocabulary.txt")

    assert vocabulary.is_valid_word("और")

    generator = HindiCandidateGenerator(vocabulary)

    assert generator.generate("और") == []

def test_code_mixed_sentence_without_false_correction():
    engine = create_multilingual_engine()

    results = engine.check_text(
        "मुझे हिदी और Pythn पसंद है।"
    )

    recommendations = {
        item.original: item.recommended
        for item in results
    }

    assert recommendations["हिदी"] == "हिंदी"
    assert recommendations["Pythn"] == "python"

    assert "और" not in recommendations

