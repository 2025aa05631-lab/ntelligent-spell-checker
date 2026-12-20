from collections import Counter
from pathlib import Path

from spellchecker.preprocessing import normalized_words


BASE_DIR = Path(__file__).resolve().parents[1]

CORPUS_PATH = BASE_DIR / "data" / "big.txt"
BASE_VOCAB_PATH = BASE_DIR / "data" / "vocabulary.txt"
OUTPUT_PATH = BASE_DIR / "data" / "expanded_vocabulary.txt"

MIN_FREQUENCY = 2


APPROVED_TECHNICAL_WORDS = {
    "python",
    "pytorch",
    "tensorflow",
    "numpy",
    "nlp",
    "transformers",
    "scikit",
    "learn",
    "machine",
    "learning",
    "artificial",
    "intelligence",
    "neural",
    "network",
    "classification",
    "regression",
    "algorithm"
}


def build_vocabulary(
    corpus_path=CORPUS_PATH,
    base_vocab_path=BASE_VOCAB_PATH,
    output_path=OUTPUT_PATH,
    min_frequency=MIN_FREQUENCY
):
    """
    Build an expanded vocabulary from a trusted corpus.

    This function does not read the evaluation dataset.
    """

    if min_frequency < 1:
        raise ValueError("min_frequency must be >= 1")

    corpus_path = Path(corpus_path)
    base_vocab_path = Path(base_vocab_path)
    output_path = Path(output_path)

    text = corpus_path.read_text(
        encoding="utf-8"
    )

    tokens = normalized_words(text)

    frequencies = Counter(tokens)

    # Retain words observed frequently enough.
    vocabulary = {
        word
        for word, count in frequencies.items()
        if count >= min_frequency
    }

    # Preserve original trusted vocabulary.
    with base_vocab_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        base_words = {
            line.strip().casefold()
            for line in file
            if line.strip()
        }

    vocabulary.update(base_words)

    # Add independently approved technical terms.
    vocabulary.update(APPROVED_TECHNICAL_WORDS)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        "\n".join(sorted(vocabulary)) + "\n",
        encoding="utf-8"
    )

    return {
        "total_tokens": len(tokens),
        "unique_corpus_words": len(frequencies),
        "expanded_vocabulary_size": len(vocabulary)
    }


if __name__ == "__main__":
    statistics = build_vocabulary()

    print("Vocabulary build completed")

    for key, value in statistics.items():
        print(f"{key}: {value}")

