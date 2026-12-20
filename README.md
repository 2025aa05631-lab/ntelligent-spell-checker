Intelligent Context-Aware Spell Checker
1. Project Overview
The Intelligent Context-Aware Spell Checker is a Python-based Natural Language Processing (NLP) application that detects spelling errors and recommends corrections using dictionary lookup, edit-distance algorithms, lexical scoring, and contextual language modeling.
The application supports English and Hindi-English code-mixed text through a Flask web interface.
Unlike traditional spell checkers that primarily rely on dictionary membership and character similarity, this application incorporates N-gram language-model probabilities to evaluate candidate words in context.
The system also provides user-controlled correction through Accept, Reject, and alternative-selection options.
1.1 Objectives
The primary objectives are:
Detect non-word spelling errors.
Investigate contextually incorrect real words.
Generate correction candidates using edit distance.
Rank English candidates using lexical and contextual evidence.
Preserve capitalization, punctuation, and character positions.
Support Hindi-English code-mixed text.
Avoid unnecessary automatic corrections.
Compare conventional and intelligent correction approaches.
Evaluate performance using labelled datasets.
Provide a web-based interface for interactive correction.
1.2 Technologies
Technology	Purpose
Python 3.12	Application implementation
Flask	REST API and web backend
JavaScript	Interactive frontend
HTML/CSS	User interface
Python regex	Unicode-aware tokenization
Python Counter	Word and N-gram frequency counting
pytest	Automated testing
CSV/JSON	Evaluation datasets and reports
The core application does not require TensorFlow or a large language model.
2. System Architecture
The application follows a modular architecture.
2.1 Processing Workflow
The main processing sequence is:
User input: The user enters text in the browser.
Flask API: /api/check receives the input.
Preprocessing: Text is normalized and tokenized while preserving character offsets.
Script detection: Tokens are classified as Latin, Devanagari, mixed, or unsupported.
Language-specific processing: English and Hindi tokens follow separate correction paths.
Candidate generation: Possible corrections are generated from trusted vocabularies.
Candidate ranking: English candidates are evaluated using lexical and contextual scores.
Correction decision: The engine determines whether sufficient evidence exists to recommend a correction.
API response: Suggestions, explanations, and positions are returned as JSON.
Frontend: The user reviews, accepts, or rejects individual suggestions.
The original text remains unchanged until the user explicitly accepts a correction.
2.2 Module Responsibilities
Module	Responsibility
preprocessing.py	Unicode tokenization and character positions
dictionary.py	English vocabulary and frequency management
candidate_generator.py	Edit-distance candidate generation
baseline.py	Conventional lexical spell checker
context_model.py	N-gram probabilities and contextual scoring
ranking.py	Combined lexical/contextual ranking
correction_engine.py	Correction decisions and explanations
multilingual.py	Script detection and Hindi-English processing
app.py	Flask application and API
evaluation/metrics.py	Evaluation metric calculations
evaluation/evaluate.py	English baseline comparison
evaluation/evaluate_multilingual.py	Multilingual evaluation
evaluation/build_vocabulary.py	Expanded English vocabulary generation
3. NLP Algorithms
3.1 Text Preprocessing
The application uses Unicode-aware regular expressions to extract words.
WORD_PATTERN = re.compile(
    r"[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*"
)
This pattern supports Unicode letters and combining marks, including those used in Devanagari.
Each token contains:
Original word.
Normalized word.
Token index.
Start character position.
End character position.
Character positions use Python's start-inclusive, end-exclusive convention.
3.2 Dictionary-Based Detection
The application checks whether normalized words exist in a trusted vocabulary.
Unknown words are considered potential spelling errors, not automatically assumed to be incorrect.
The English vocabulary is generated using Peter Norvig's big.txt corpus, an initial vocabulary, and approved technical terms.
The generated vocabulary contains 20,876 unique words.
The Hindi vocabulary contains 26 approved words.
3.3 Edit-Distance Candidate Generation
English candidate generation supports four operations:
Insertion.
Deletion.
Replacement.
Adjacent transposition.
Two candidate-search strategies are available:
Strategy	Behavior
nearest	Prefer valid distance-1 candidates; search distance 2 when necessary
all	Consider valid candidates within both supported distances
The conventional baseline uses nearest.
The intelligent correction engine uses the configured strategy depending on whether the original word is recognized.
3.4 Lexical Scoring
English lexical scoring combines four features:
S_L=0.5B+0.2F+0.2L+0.1O
Where:
B: Edit-distance score.
F: Word-frequency score.
L: Word-length similarity.
O: Character overlap.
The edit-distance component is:
B=\frac{1}{d+1}
Here, d represents the minimum supported character-edit distance.
The score is a heuristic ranking value, not a calibrated probability.
3.5 N-Gram Language Modeling
The contextual model uses unigram, bigram, and trigram statistics.
A trigram model estimates:
P(w_i\mid w_{i-2},w_{i-1})
Laplace smoothing is applied:
P(w\mid c)=\frac{Count(c,w)+1}{Count(c)+V}
Where V is the vocabulary size used by the language model.
The implementation also supports backoff to shorter contexts when longer contexts are unavailable.
3.6 Contextual Candidate Scoring
The contextual model evaluates local word predictions affected by a candidate substitution.
It uses average log probabilities:
S_C=\frac{1}{N}\sum_{i=1}^{N}\ln(P_i)
Higher values indicate more probable local sequences according to the trained model.
This approach reduces numerical underflow when combining small probabilities.
3.7 Combined Ranking
English candidate ranking combines normalized lexical and contextual scores:
S_{\text{final}}=0.6S_L+0.4S_C
The weights are experimental configuration values.
Min-max normalization is applied within the candidate set.
The final ranking score must not be interpreted as a confidence percentage.
3.8 Conservative Real-Word Correction
For recognized English words, the correction engine uses contextual improvement:
\Delta=S_C(\text{alternative})-S_C(\text{original})
The evidence-aware policy requires:
An observed supporting trigram.
A candidate at edit distance 1.
Contextual improvement meeting the configured threshold.
The experimental contextual threshold is 0.6.
When evidence is insufficient, the original word is preserved.
4. Multilingual Support
4.1 Script Detection
The multilingual module identifies:
Latin script.
Devanagari script.
Mixed-script tokens.
Unsupported scripts.
Neutral input.
Script detection is not equivalent to language identification.
4.2 Hindi Vocabulary
Hindi words are validated against a separate UTF-8 vocabulary.
Recognized Hindi words are preserved.
Unknown Hindi words are evaluated against approved vocabulary candidates.
4.3 Hindi Candidate Generation
Hindi spelling correction uses Unicode grapheme clusters and an optimal-string-alignment edit-distance algorithm.
Supported operations include insertion, deletion, substitution, and adjacent transposition.
Candidates are ranked by edit distance.
Unlike English correction, the current Hindi implementation does not use a trained Hindi contextual language model.
4.4 Code-Mixed Text
For example:
Input:
मुझे हिदी और Pythn पसंद है।
Suggestions:
हिदी → हिंदी
Pythn → python
The recognized Hindi word और is preserved.
5. Web Application
5.1 API
The application exposes:
POST /api/check
Example request:
{
  "text": "I want to sleap now."
}
Example response structure:
{
  "original_text": "I want to sleap now.",
  "suggestion_count": 1,
  "suggestions": [
    {
      "original": "sleap",
      "token_index": 3,
      "start": 10,
      "end": 15,
      "error_type": "non_word",
      "recommended": "sleep",
      "alternatives": [],
      "context_improvement": null,
      "explanation": "A correction was identified using spelling similarity and sentence context."
    }
  ]
}
The response above illustrates the API structure. Actual alternatives and explanations depend on the loaded model.
5.2 Frontend Features
The frontend supports:
Text input.
Spelling analysis.
Error highlighting.
Correction explanations.
Alternative selection.
Accept and Reject actions.
Corrected-text preview.
Copying corrected text.
Resetting the interface.
Corrections are applied only after user acceptance.
6. Evaluation Methodology
6.1 English Dataset
The English evaluation uses 30 labelled sentences across six categories:
Non-word errors.
Real-word errors.
Correct sentences.
Multiple spelling errors.
Domain-specific vocabulary.
Capitalization and punctuation.
Evaluation is performed at the token-occurrence level.
6.2 Metrics
The following metrics are calculated:
Precision=\frac{TP}{TP+FP}
Recall=\frac{TP}{TP+FN}
F1=\frac{2TP}{2TP+FP+FN}
CorrectionAccuracy=
\frac{\text{Correct top recommendations}}{\text{Actual errors}}
FalseCorrectionRate=
\frac{\text{Incorrect recommendations on correct tokens}}
{\text{Total correct tokens}}
Unresolved detections and false warnings are reported separately.
6.3 English Evaluation Results
The latest evidence-aware English evaluation produced:
Metric	Conventional baseline	Intelligent model
Precision	90.48%	90.48%
Recall	79.17%	79.17%
F1-score	84.44%	84.44%
Correction accuracy	45.83%	45.83%
False correction rate	1.98%	1.98%
The evidence-aware policy reduced unnecessary corrections but also restricted real-word correction opportunities.
These results were obtained from the controlled English evaluation dataset.
6.4 Multilingual Evaluation
The multilingual evaluation contains 20 labelled sentences covering:
Correct Hindi.
Hindi spelling errors.
Correct Hindi-English code mixing.
Code-mixed spelling errors.
Metric	V0	V1
Precision	11.24%	100%
Recall	100%	100%
F1-score	20.20%	100%
Correction accuracy	50%	100%
False correction rate	28.89%	0%
False warning rate	58.89%	0%
V1 confusion-matrix results:
TP = 10
FP = 0
FN = 0
TN = 90
These are controlled development-set results. They do not establish equivalent performance on unseen multilingual text.
7. Known Limitations
The application has the following limitations:
English contextual training uses a small demonstration corpus.
Real-word correction is conservative and may miss valid correction opportunities.
Vocabulary coverage affects detection and candidate quality.
Hindi vocabulary coverage is limited.
Hindi candidate ranking does not use sentence-level contextual probabilities.
Latin tokens extracted from code-mixed sentences lose their surrounding Hindi context.
Exhaustive edit-distance-2 generation can be computationally expensive.
Min-max-normalized ranking scores are not calibrated confidence probabilities.
Technical identifiers and unsupported scripts require more specialized handling.
Python and JavaScript use different Unicode string-indexing conventions for some characters.
7.1 Future Improvements
Potential enhancements include:
Larger independent contextual training corpora.
Interpolated N-gram probabilities.
Better real-word correction calibration.
Expanded Hindi vocabulary.
Hindi contextual language modeling.
Candidate caching and search optimization.
Additional multilingual evaluation datasets.
Improved handling of technical identifiers.
Independent held-out evaluation.
8. Installation and Execution
8.1 Windows
From the project directory:
python -m venv .venv
Activate:
.\.venv\Scripts\Activate.ps1
Install dependencies:
python -m pip install -r requirements.txt
Run tests:
python -m pytest tests/ -q
Start Flask:
python app.py
Open:
http://127.0.0.1:5000
8.2 Linux VM
Transfer the project source code and required data files to the Linux VM.
Do not transfer the Windows virtual environment.
Verify Python:
python3 --version
Create a virtual environment:
python3 -m venv .venv
Activate:
source .venv/bin/activate
Install dependencies:
python -m pip install -r requirements.txt
Run tests:
python -m pytest tests/ -q
Start Flask:
python app.py
For local access on the VM:
http://127.0.0.1:5000
For remote access, SSH port forwarding is recommended.
The Flask development server should not be exposed publicly with debug mode enabled.
9. Running Evaluations
9.1 English
python -m evaluation.evaluate
9.2 Multilingual
python -m evaluation.evaluate_multilingual
9.3 Vocabulary Generation
If the source corpus is available:
python -m evaluation.build_vocabulary
The generated vocabulary is stored in:
data/expanded_vocabulary.txt
9.4 Evaluation Reports
Reports are stored under:
evaluation/results/
They include token-level predictions, category comparisons, and multilingual metrics.
10. Testing
The application uses pytest for automated verification.
The test suite covers:
Preprocessing and Unicode tokenization.
Dictionary management.
Candidate generation.
Contextual probabilities.
Lexical and contextual ranking.
Correction decisions.
Flask API validation.
Evaluation metrics.
Multilingual script detection.
Hindi candidate generation.
Multilingual integration.
Latest Verified Windows Result
115 passed in 1.85s
Linux test results must be recorded separately after execution on the target VM.
11. Linux VM Validation Evidence
The following evidence should be captured during final deployment.
Evidence ID	Description
E01	Linux distribution and Python version
E02	Virtual environment setup
E03	Dependency installation
E04	Complete pytest results
E05	English evaluation results
E06	Multilingual evaluation results
E07	Flask application startup
E08	English correction demonstration
E09	Hindi correction demonstration
E10	Hindi-English correction demonstration
E11	Accept/Reject interactions
E12	Correctly spelled text preservation
Terminal output can be captured using:
python -m pytest tests/ -v 2>&1 | tee pytest_results.log
python -m evaluation.evaluate 2>&1 | tee english_evaluation.log
python -m evaluation.evaluate_multilingual 2>&1 | tee multilingual_evaluation.log
These logs should be accompanied by relevant screenshots.
12. References
The implementation was developed using concepts from the following classroom materials:
Spell_Checker_Nov2026: Dictionary-based spelling correction, edit distance, candidate generation, and lexical scoring.
Grammar_Correction_NN_Nov2026: Neural-network grammar correction using LSTM and encoder-decoder architectures.
Spelling_and_Grammar_correction_LLM_Nov2026: LLM-based spelling and grammar correction using Ollama and TinyLlama.
Peter Norvig's big.txt corpus: https://norvig.com
13. Conclusion
The project demonstrates a modular spelling-correction system combining traditional dictionary-based techniques with statistical contextual language modeling.
The English implementation supports lexical and contextual candidate ranking, while the multilingual extension introduces Unicode-aware processing, script detection, and grapheme-based Hindi correction.
Experimental evaluation demonstrates the importance of vocabulary coverage, contextual evidence, and conservative correction decisions.
The application preserves user control by providing suggestions rather than automatically modifying the original text.

