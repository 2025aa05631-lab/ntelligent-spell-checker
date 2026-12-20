import pytest

from evaluation.build_vocabulary import build_vocabulary


def test_vocabulary_builder(tmp_path):

    corpus = tmp_path / "corpus.txt"
    base_vocab = tmp_path / "base.txt"
    output = tmp_path / "expanded.txt"

    corpus.write_text(
        "Python is useful. Python supports learning. "
        "Learning is useful.",
        encoding="utf-8"
    )

    base_vocab.write_text(
        "hello\nworld\n",
        encoding="utf-8"
    )

    stats = build_vocabulary(
        corpus_path=corpus,
        base_vocab_path=base_vocab,
        output_path=output,
        min_frequency=2
    )

    words = set(
        output.read_text(
            encoding="utf-8"
        ).splitlines()
    )

    assert "python" in words
    assert "learning" in words
    assert "useful" in words

    assert "hello" in words
    assert "world" in words

    assert "supports" not in words

    assert stats["total_tokens"] == 9


def test_invalid_frequency(tmp_path):

    with pytest.raises(ValueError):
        build_vocabulary(
            corpus_path=tmp_path / "missing.txt",
            min_frequency=0
        )

