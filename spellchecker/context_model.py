from collections import Counter
import math
from spellchecker.preprocessing import normalized_words
###
# sentences = [
#     "I want to learn Python",
#     "I want to learn Java",
#     "I want to learn Python",
#     "I want to eat pizza"
# ]

#trigram_counts = Counter()

#for sentence in sentences:
#   words = sentence.lower().split()

#   for i in range(len(words) - 2):
#       trigram = tuple(words[i:i+3])
#       trigram_counts[trigram] += 1

#print(trigram_counts)
###

class ContextModel:

    def __init__(self):
        # Stores frequencies of one-word contexts (for potential future use)
        self.unigram_counts = Counter()

        # Stores frequencies of two-word contexts (for potential future use)
        self.bigram_counts = Counter()

        # Stores frequencies of three-word sequences
        self.trigram_counts = Counter()

        # Stores frequencies of two-word contexts
        self.context_counts = Counter()

        # Stores unique words encountered during training
        self.vocabulary = set()

    def tokenize(self, sentence):
        """
        Convert a sentence into normalized tokens
        using the shared preprocessing module
        """
        #Convert a sentence into lowercase tokens.
        #This wont hadle punctuation and special characters correctly.
        #return sentence.lower().split()
        return normalized_words(sentence)

    def train(self, sentences):
        """
        Learn trigram and context frequencies
        from the training sentences.
        """

        for sentence in sentences:

            words = self.tokenize(sentence)

            # Update vocabulary
            self.vocabulary.update(words)

            # Generate count individual words
            self.unigram_counts.update(words)

            # Generate bigrams
            for i in range(len(words) - 1):
                bigram = tuple(words[i:i+2])
                self.bigram_counts[bigram] += 1

            # Generate trigrams
            for i in range(len(words) - 2):

                context = tuple(words[i:i+2])
                trigram = tuple(words[i:i+3])

                # Count the context
                self.context_counts[context] += 1

                # Count the complete trigram
                self.trigram_counts[trigram] += 1

    def get_ngram_count(self, trigram):
        return self.trigram_counts[tuple(trigram)]

    def get_context_count(self, context):
        return self.context_counts[tuple(context)]

    def probability(self, context, candidate):
        """
        Calculate the Laplace-smoothed probability
        of a candidate word given a two-word context.

        P(candidate | context) =
            (trigram_count + 1) / (context_count + vocabulary_size)
        """

        context = tuple(context)
        candidate = candidate.lower()

        # Construct the trigram
        trigram = context + (candidate,)

        # Get frequencies learned during training
        trigram_count = self.get_ngram_count(trigram)
        context_count = self.get_context_count(context)

        # Vocabulary size
        vocabulary_size = len(self.vocabulary)

        # Prevent calculation before training
        if vocabulary_size == 0:
            raise ValueError("ContextModel must be trained first.")

        # Apply Laplace smoothing
        probability = (
            (trigram_count + 1) /
            (context_count + vocabulary_size)
        )

        return probability

    def probability_with_backoff(self, context, candidate):
        """
        Estimate candidate probability using:
        1. Trigram, when two-word context is observed.
        2. Bigram, when only the last context word is observed.
        3. Unigram, when neither context is observed.
        """

        context = tuple(word.lower() for word in context)
        candidate = candidate.lower()

        vocabulary_size = len(self.vocabulary)

        if vocabulary_size == 0:
            raise ValueError("ContextModel must be trained first.")

        # Stage 1: Trigram probability
        if len(context) >= 2:
            trigram_context = context[-2:]

            if self.context_counts[trigram_context] > 0:
                return self.probability(
                    trigram_context,
                    candidate
                )

        # Stage 2: Bigram probability
        if len(context) >= 1:
            previous_word = context[-1]

            context_count = sum(
                count
                for (w1, w2), count in self.bigram_counts.items()
                if w1 == previous_word
            )

            if context_count > 0:
                bigram_count = self.bigram_counts[
                    (previous_word, candidate)
                ]

                return (
                    (bigram_count + 1) /
                    (context_count + vocabulary_size)
                )

        # Stage 3: Unigram probability
        total_words = sum(self.unigram_counts.values())

        return (
            (self.unigram_counts[candidate] + 1) /
            (total_words + vocabulary_size)
        )

    def score_candidate(self, sentence, word_index, candidate):
        """
        Score a candidate using the N-gram predictions affected
        by replacing the word at word_index.

        Returns the average natural log probability.
        Higher scores are better.
        """

        words = self.tokenize(sentence)

        if not words:
            raise ValueError("Sentence must not be empty.")

        if not 0 <= word_index < len(words):
            raise IndexError("word_index is outside the sentence.")

        candidate = candidate.lower()

        if not candidate:
            raise ValueError("Candidate must not be empty.")

        # Replace only the target word.
        words[word_index] = candidate

        log_probabilities = []

        # A trigram model can be affected at the target position
        # and the following two positions.
        end_index = min(word_index + 3, len(words))

        for i in range(word_index, end_index):

            # Use up to two preceding words as context.
            context = tuple(words[max(0, i - 2):i])

            # Calculate probability using trigram/bigram/unigram backoff.
            probability = self.probability_with_backoff(
                context,
                words[i]
            )

            log_probability = math.log(probability)

            log_probabilities.append(log_probability)

        return sum(log_probabilities) / len(log_probabilities)

    def has_context_evidence(
        self,
        sentence: str,
        word_index: int,
        candidate: str
    ) -> bool:
        """
        Return True when at least one trigram involving
        the candidate was observed during training.
        """

        words = self.tokenize(sentence)

        if not 0 <= word_index < len(words):
            return False

        words[word_index] = candidate.casefold()

        start = max(0, word_index - 2)
        end = min(word_index + 1, len(words) - 2)

        for i in range(start, end + 1):

            trigram = tuple(words[i:i + 3])

            if self.trigram_counts[trigram] > 0:
                return True

        return False
# sentences = [
#     "I want to learn Python",
#     "I want to learn Java",
#     "I want to learn Python",
#     "I want to eat pizza"
# ]

# model = ContextModel()
# model.train(sentences)

# print(model.get_ngram_count(("want", "to", "learn")))
# print(model.get_ngram_count(("want", "to", "eat")))
# print(model.get_context_count(("want", "to")))
# print(len(model.vocabulary))

