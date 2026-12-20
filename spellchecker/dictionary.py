from pathlib import Path
from collections import Counter
from spellchecker.preprocessing import normalize_word


class WordDictionary:

    def __init__(self):
        self.words = set()
        self.word_frequency = Counter()

    def load_words(self, file_path: str):
        """
        Load dictionary words from a UTF-8 text file.
        Expected format: one word per line.
        """
        path = Path(file_path)

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                word = normalize_word(line.strip())

                if word:
                    self.words.add(word)

                    if word not in self.word_frequency:
                        #default frequency for newly added words
                        self.word_frequency[word] = 1

    def is_valid_word(self, word: str) -> bool:
        """
        Check whether a normalized word exists
        in the dictionary.
        """
        return normalize_word(word) in self.words

    def vocabulary_size(self) -> int:
        return len(self.words)

    def get_frequency(self, word: str) -> int:
        """
        Return the stored frequency of a word.
        Unknown words have frequency zero.
        """
        word = normalize_word(word)
        return self.word_frequency[word]

    def add_words(self, words, frequency: int = 1):
        """
        Add custom vocabulary words with an assigned frequency.

        The assigned frequency is a configurable weight,
        not necessarily an observed corpus count.
        """
        if frequency < 1:
            raise ValueError("frequency must be >= 1")

        for word in words:
            normalized = normalize_word(word.strip())

            if normalized:
                self.words.add(normalized)
                self.word_frequency[normalized] = frequency

    def learn_frequencies(self, sentences):
        """
        Learn observed word frequencies from text sentences.
        """
        from spellchecker.preprocessing import normalized_words

        for sentence in sentences:
            words = normalized_words(sentence)

            self.word_frequency.update(words)
            self.words.update(words)

