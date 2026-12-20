import csv
import json
from pathlib import Path

from spellchecker.preprocessing import tokenize_with_positions


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "multilingual_test.csv"
)


def test_multilingual_dataset():

    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) >= 20

    for row in rows:
        tokens = tokenize_with_positions(row["input_text"])
        annotations = json.loads(row["error_annotations"])

        assert len(annotations) == int(row["expected_errors"])

        for annotation in annotations:
            index = annotation["token_index"]

            assert 0 <= index < len(tokens), (
                f"Case {row['id']}: invalid token index {index}"
            )

            assert tokens[index].original == annotation["original"], (
                f"Case {row['id']}: expected "
                f"{annotation['original']!r}, "
                f"found {tokens[index].original!r}"
            )

        for token in tokens:
            assert (
                row["input_text"][token.start:token.end]
                == token.original
            )

