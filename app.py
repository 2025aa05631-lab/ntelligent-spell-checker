"""
from flask import Flask

app = Flask(__name__)


@app.get("/")
def index():
    return "Intelligent Spell Checker is running."
"""
from dataclasses import asdict
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from spellchecker.dictionary import WordDictionary
from spellchecker.context_model import ContextModel
from spellchecker.correction_engine import CorrectionEngine

from spellchecker.multilingual import (
    HindiVocabulary,
    MultilingualCorrectionEngine
)

BASE_DIR = Path(__file__).resolve().parent

MAX_TEXT_LENGTH = 5000


def build_engine():
    """
    Initialize the NLP components once.

    This uses a controlled demonstration corpus.
    Replace it with a separate training corpus before
    formal assignment evaluation.
    """

    dictionary = WordDictionary()

    dictionary.load_words(
        str(BASE_DIR / "data" / "expanded_vocabulary.txt")
    )

    # Additional trusted words needed for the demo.
    dictionary.add_words([
        "i", "a", "from", "my",
        "now", "slap", "pizza"
    ])

    context_model = ContextModel()

    training_sentences = [
        "I want to sleep now",
        "I want to sleep now",
        "I want to sleep now",
        "I want to eat pizza",
        "I received a message from my manager",
        "I received a message from my manager",
        "I received a message from my manager",
        "I received a massage yesterday"
    ]

    context_model.train(training_sentences)

    return CorrectionEngine(
        dictionary=dictionary,
        context_model=context_model,
        real_word_threshold=0.6,
        max_distance=2,
        top_k=5
    )


def build_multilingual_engine():
    """
    Initialize the Hindi-English correction coordinator.
    """

    english_engine = build_engine()

    hindi_vocabulary = HindiVocabulary()

    hindi_vocabulary.load_words(
        str(BASE_DIR / "data" / "hindi_vocabulary.txt")
    )

    return MultilingualCorrectionEngine(
        english_engine=english_engine,
        hindi_vocabulary=hindi_vocabulary,
        max_distance=2,
        top_k=5
    )


def create_app(engine=None):
    """
    Flask application factory.

    engine:
        Optional injected engine for automated testing.
    """

    app = Flask(__name__)

    app.config["JSON_SORT_KEYS"] = False

    #correction_engine = engine if engine is not None else build_engine() # [UNCLEAR: right edge of line 108 cut off]
    correction_engine = (
        engine
        if engine is not None
        else build_multilingual_engine()
    )

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/check")
    def check_text():

        # Require JSON input.
        if not request.is_json:
            return jsonify({
                "error": "Content-Type must be application/json"
            }), 415

        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            return jsonify({
                "error": "Request body must be a JSON object"
            }), 400

        text = payload.get("text")

        if not isinstance(text, str):
            return jsonify({
                "error": "'text' must be a string"
            }), 400

        if len(text) > MAX_TEXT_LENGTH:
            return jsonify({
                "error": (
                    f"Text exceeds maximum length "
                    f"of {MAX_TEXT_LENGTH} characters"
                )
            }), 400

        # Empty text is valid and produces no suggestions.
        if not text.strip():
            return jsonify({
                "original_text": text,
                "suggestions": [],
                "suggestion_count": 0
            }), 200

        # Invoke the existing correction engine.
        suggestions = correction_engine.check_text(text)

        # Convert dataclasses to JSON-compatible dictionaries.
        serialized = [
            asdict(suggestion)
            for suggestion in suggestions
        ]

        return jsonify({
            "original_text": text,
            "suggestions": serialized,
            "suggestion_count": len(serialized)
        }), 200

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )

