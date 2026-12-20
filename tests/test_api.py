import pytest

from app import create_app

class FakeCorrectionEngine:
    """
    Controlled engine for testing Flask behavior
    independently of the NLP implementation.
    """

    def check_text(self, text):
        return []


@pytest.fixture
def client():

    app = create_app(
        engine=FakeCorrectionEngine()
    )

    app.config["TESTING"] = True

    with app.test_client() as client:
        yield client


def test_check_valid_request(client):

    response = client.post(
        "/api/check",
        json={"text": "I want to sleep now"}
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["original_text"] == "I want to sleep now"
    assert data["suggestions"] == []
    assert data["suggestion_count"] == 0


def test_empty_text(client):

    response = client.post(
        "/api/check",
        json={"text": ""}
    )

    assert response.status_code == 200
    assert response.get_json()["suggestions"] == []


def test_missing_text(client):

    response = client.post(
        "/api/check",
        json={}
    )

    assert response.status_code == 400


def test_invalid_text_type(client):

    response = client.post(
        "/api/check",
        json={"text": 123}
    )

    assert response.status_code == 400


def test_non_json_request(client):

    response = client.post(
        "/api/check",
        data="I want to sleep",
        content_type="text/plain"
    )

    assert response.status_code == 415


def test_invalid_json_body(client):

    response = client.post(
        "/api/check",
        data="{invalid-json",
        content_type="application/json"
    )

    assert response.status_code == 400


def test_text_too_long(client):

    response = client.post(
        "/api/check",
        json={"text": "a" * 5001}
    )

    assert response.status_code == 400


def test_method_not_allowed(client):

    response = client.get("/api/check")

    assert response.status_code == 405

from spellchecker.dictionary import WordDictionary
from spellchecker.context_model import ContextModel
from spellchecker.correction_engine import CorrectionEngine


def test_api_with_real_engine():

    dictionary = WordDictionary()

    dictionary.add_words([
        "i", "want", "to", "sleep", "now"
    ])

    context_model = ContextModel()

    context_model.train([
        "I want to sleep now",
        "I want to sleep now"
    ])

    engine = CorrectionEngine(
        dictionary=dictionary,
        context_model=context_model,
        max_distance=1
    )

    app = create_app(engine=engine)
    app.config["TESTING"] = True

    with app.test_client() as client:

        response = client.post(
            "/api/check",
            json={"text": "I want to sleap now"}
        )

        assert response.status_code == 200

        data = response.get_json()

        assert data["original_text"] == "I want to sleap now"

        correction = next(
            item
            for item in data["suggestions"]
            if item["original"] == "sleap"
        )

        assert correction["recommended"] == "sleep"
        assert correction["error_type"] == "non_word"
        assert correction["start"] == 10
        assert correction["end"] == 15

        assert data["suggestion_count"] == len(data["suggestions"])

from app import build_multilingual_engine

def test_api_hindi_correction():

    app = create_app(
        engine=build_multilingual_engine()
    )

    app.config["TESTING"] = True

    with app.test_client() as client:
        response = client.post(
            "/api/check",
            json={
                "text": "मुझे हिदी सीखना पसंद है।"
            }
        )

        assert response.status_code == 200

        data = response.get_json()

        correction = next(
            item for item in data["suggestions"]
            if item["original"] == "हिदी"
        )

        assert correction["recommended"] == "हिंदी"


def test_api_code_mixed_correction():

    app = create_app(
        engine=build_multilingual_engine()
    )

    app.config["TESTING"] = True

    with app.test_client() as client:
        response = client.post(
            "/api/check",
            json={
                "text": "मैं Pythn सीख रहा हूँ!"
            }
        )

        assert response.status_code == 200

        data = response.get_json()

        correction = next(
            item for item in data["suggestions"]
            if item["original"] == "Pythn"
        )

        assert correction["recommended"] == "python"


def test_api_english_regression():

    app = create_app(
        engine=build_multilingual_engine()
    )

    app.config["TESTING"] = True

    with app.test_client() as client:
        response = client.post(
            "/api/check",
            json={
                "text": "I want to sleap now."
            }
        )

        assert response.status_code == 200

        data = response.get_json()

        correction = next(
            item for item in data["suggestions"]
            if item["original"] == "sleap"
        )

        assert correction["recommended"] == "sleep"

