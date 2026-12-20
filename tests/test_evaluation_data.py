import csv
import json
from collections import Counter
from pathlib import Path

from spellchecker.preprocessing import tokenize_with_positions


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "english_test.csv"
)


def test_english_dataset_structure():

    expected_columns = {
        "id",
        "category",
        "input_text",
        "expected_text",
        "expected_errors",
        "error_annotations",
        "notes"
    }

    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        # Verify CSV headers
        assert set(reader.fieldnames) == expected_columns

        rows = list(reader)

    # Verify total test cases
    assert len(rows) >= 30

    # Verify category distribution
    categories = Counter(
        row["category"]
        for row in rows
    )

    assert len(categories) == 6

    for category, count in categories.items():
        assert count >= 5

    # Verify CSV columns are correctly aligned
    for row_number, row in enumerate(rows, start=2):

        assert None not in row, (
            f"Unexpected extra CSV columns at line {row_number}"
        )

        assert all(
            value is not None
            for value in row.values()
        ), (
            f"Missing CSV values at line {row_number}"
        )


def test_error_annotations():

    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    for row in rows:

        tokens = tokenize_with_positions(
            row["input_text"]
        )

        try:
            annotations = json.loads(
                row["error_annotations"]
            )
        except (json.JSONDecodeError, TypeError) as error:
            raise AssertionError(
                f"Invalid error_annotations in test case "
                f"{row['id']}: {row['error_annotations']!r}"
            ) from error

        assert len(annotations) == int(
            row["expected_errors"]
        )

        for annotation in annotations:

            token_index = annotation["token_index"]

            assert 0 <= token_index < len(tokens)

            actual_word = tokens[token_index].original

            assert actual_word == annotation["original"], (
                f"Case {row['id']}: "
                f"Expected {annotation['original']!r}, "
                f"found {actual_word}"
            )

