import logging

from spellchecker.dictionary import WordDictionary


logger = logging.getLogger(__name__)


def test_dictionary_loading():

    dictionary = WordDictionary()
    dictionary.load_words("data/vocabulary.txt")

    logger.debug("===== DICTIONARY CONTENTS =====")
    logger.debug("Vocabulary size: %d", dictionary.vocabulary_size())
    logger.debug("Words: %s", sorted(dictionary.words))

    assert dictionary.vocabulary_size() == 16


def test_dictionary_normalization():

    dictionary = WordDictionary()
    dictionary.load_words("data/vocabulary.txt")

    assert dictionary.is_valid_word("Python") is True
    assert dictionary.is_valid_word("PYTHON") is True
    assert dictionary.is_valid_word("python") is True


def test_unknown_word():

    dictionary = WordDictionary()
    dictionary.load_words("data/vocabulary.txt")

    assert dictionary.is_valid_word("programing") is False
    assert dictionary.is_valid_word("programming") is True


def test_default_frequency():

    dictionary = WordDictionary()
    dictionary.load_words("data/vocabulary.txt")

    assert dictionary.get_frequency("python") == 1
    assert dictionary.get_frequency("PYTHON") == 1
    assert dictionary.get_frequency("unknown") == 0


def test_custom_vocabulary():

    dictionary = WordDictionary()
    dictionary.load_words("data/vocabulary.txt")

    dictionary.add_words(
        ["TensorFlow", "PyTorch", "Transformers"],
        frequency=5
    )

    logger.debug("===== CUSTOM VOCABULARY =====")
    logger.debug("Vocabulary size: %d", dictionary.vocabulary_size())
    logger.debug(
        "TensorFlow frequency: %d",
        dictionary.get_frequency("tensorflow")
    )

    assert dictionary.vocabulary_size() == 19
    assert dictionary.is_valid_word("TensorFlow")
    assert dictionary.is_valid_word("PYTORCH")
    assert dictionary.get_frequency("tensorflow") == 5


def test_learn_frequencies():

    dictionary = WordDictionary()

    sentences = [
        "Python is useful",
        "Python is popular",
        "I love Python"
    ]

    dictionary.learn_frequencies(sentences)

    logger.debug("===== LEARNED FREQUENCIES =====")
    logger.debug(
        "Python frequency: %d",
        dictionary.get_frequency("python")
    )

    assert dictionary.get_frequency("python") == 3
    assert dictionary.get_frequency("is") == 2
    assert dictionary.get_frequency("useful") == 1
    assert dictionary.is_valid_word("popular")

