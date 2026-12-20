"use strict";

// ---------------------------------------------------------------------------
// DOM elements
// ---------------------------------------------------------------------------

const inputText = document.getElementById("inputText");
const checkButton = document.getElementById("checkButton");
const resetButton = document.getElementById("resetButton");
const copyButton = document.getElementById("copyButton");

const statusMessage = document.getElementById("statusMessage");
const highlightedText = document.getElementById("highlightedText");
const suggestionsList = document.getElementById("suggestionsList");
const correctedPreview = document.getElementById("correctedPreview");

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------

let originalText = "";
let suggestions = [];
let decisions = new Map();
let requestController = null;

// ---------------------------------------------------------------------------
// Utility functions
// ---------------------------------------------------------------------------

function setStatus(message) {
    statusMessage.textContent = message;
}

function getSuggestionKey(suggestion) {
    return `${suggestion.start}:${suggestion.end}`;
}

function preserveCase(original, replacement) {
    if (original === original.toUpperCase()) {
        return replacement.toUpperCase();
    }

    if (
        original.length > 0 &&
        original[0] === original[0].toUpperCase() &&
        original.slice(1) === original.slice(1).toLowerCase()
    ) {
        return (
            replacement.charAt(0).toUpperCase() +
            replacement.slice(1)
        );
    }

    return replacement;
}

function clearResults() {
    originalText = "";
    suggestions = [];
    decisions.clear();

    highlightedText.textContent = "";
    suggestionsList.replaceChildren();
    correctedPreview.textContent = "";

    copyButton.disabled = true;
}

// ---------------------------------------------------------------------------
// API request
// ---------------------------------------------------------------------------

async function checkSpelling() {
    const text = inputText.value;

    if (!text.trim()) {
        clearResults();
        setStatus("Please enter text to analyze.");
        return;
    }

    // Cancel any previous pending request.
    if (requestController) {
        requestController.abort();
    }

    const controller = new AbortController();
    requestController = controller;

    checkButton.disabled = true;
    setStatus("Analyzing text...");

    try {
        const response = await fetch("/api/check", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ text }),
            signal: controller.signal
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.error || "Unable to analyze text."
            );
        }

        originalText = data.original_text;
        suggestions = data.suggestions;
        decisions.clear();

        renderHighlightedText();
        renderSuggestions();
        renderCorrectedPreview();

        setStatus(
            `${data.suggestion_count} suggestion(s) found.`
        );

    } catch (error) {
        if (error.name !== "AbortError") {
            clearResults();
            setStatus(`Error: ${error.message}`);
        }

    } finally {
        if (requestController === controller) {
            requestController = null;
            checkButton.disabled = false;
        }
    }
}

// ---------------------------------------------------------------------------
// Highlight original text
// ---------------------------------------------------------------------------

function renderHighlightedText() {
    highlightedText.replaceChildren();

    let position = 0;

    const ordered = [...suggestions].sort(
        (a, b) => a.start - b.start
    );

    for (const suggestion of ordered) {
        if (
            suggestion.start < position ||
            suggestion.end > originalText.length ||
            suggestion.end <= suggestion.start
        ) {
            continue;
        }

        // Preserve text before the highlighted word.
        highlightedText.appendChild(
            document.createTextNode(
                originalText.slice(position, suggestion.start)
            )
        );

        const span = document.createElement("span");

        span.className = "error-highlight";
        span.textContent = originalText.slice(
            suggestion.start,
            suggestion.end
        );

        span.title = suggestion.explanation;

        highlightedText.appendChild(span);

        position = suggestion.end;
    }

    // Preserve remaining text.
    highlightedText.appendChild(
        document.createTextNode(originalText.slice(position))
    );
}

// ---------------------------------------------------------------------------
// Render suggestion cards
// ---------------------------------------------------------------------------

function renderSuggestions() {
    suggestionsList.replaceChildren();

    if (suggestions.length === 0) {
        suggestionsList.textContent =
            "No correction suggestions were found.";
        return;
    }

    suggestions.forEach((suggestion, index) => {
        const card = document.createElement("div");
        card.className = "suggestion-card";

        const heading = document.createElement("h3");
        heading.textContent =
            `${index + 1}. ${suggestion.original}`;

        const type = document.createElement("p");
        type.textContent =
            `Error type: ${suggestion.error_type}`;

        const explanation = document.createElement("p");
        explanation.textContent = suggestion.explanation;

        if (!suggestion.recommended &&
            suggestion.alternatives.length === 0) {

            card.appendChild(heading);
            card.appendChild(type);
            card.appendChild(explanation);

            suggestionsList.appendChild(card);

            return;
        }

        const label = document.createElement("label");
        label.textContent = "Choose correction:";

        const select = document.createElement("select");
        const selectId = `correction-${index}`;
        select.id = selectId;
        label.htmlFor = selectId;

        const candidateWords = [
            suggestion.recommended,
            ...suggestion.alternatives.map(
                item => item.candidate
            )
        ].filter(Boolean);

        const uniqueWords = [...new Set(candidateWords)];

        uniqueWords.forEach(word => {
            const option = document.createElement("option");

            option.value = word;
            option.textContent = word;

            select.appendChild(option);
        });

        if (suggestion.recommended) {
            select.value = suggestion.recommended;
        }

        const actions = document.createElement("div");
        actions.className = "actions";

        const acceptButton = document.createElement("button");
        acceptButton.type = "button";
        acceptButton.textContent = "Accept";

        const rejectButton = document.createElement("button");
        rejectButton.type = "button";
        rejectButton.textContent = "Reject";
        rejectButton.className = "secondary";

        const key = getSuggestionKey(suggestion);

        acceptButton.addEventListener("click", () => {
            const selectedWord = select.value;

            if (!selectedWord) {
                return;
            }

            decisions.set(key, {
                action: "accept",
                replacement: selectedWord
            });

            card.classList.remove("rejected");
            card.classList.add("accepted");

            renderCorrectedPreview();
        });

        rejectButton.addEventListener("click", () => {
            decisions.set(key, {
                action: "reject"
            });

            card.classList.remove("accepted");
            card.classList.add("rejected");

            renderCorrectedPreview();
        });

        actions.appendChild(acceptButton);
        actions.appendChild(rejectButton);

        card.appendChild(heading);
        card.appendChild(type);
        card.appendChild(explanation);
        card.appendChild(label);
        card.appendChild(select);
        card.appendChild(actions);

        suggestionsList.appendChild(card);
    });
}

// ---------------------------------------------------------------------------
// Build corrected text from original offsets
// ---------------------------------------------------------------------------

function buildCorrectedText() {
    let result = "";
    let position = 0;

    const ordered = [...suggestions].sort(
        (a, b) => a.start - b.start
    );

    for (const suggestion of ordered) {
        if (
            suggestion.start < position ||
            suggestion.end > originalText.length ||
            suggestion.end <= suggestion.start
        ) {
            continue;
        }

        result += originalText.slice(
            position,
            suggestion.start
        );

        const key = getSuggestionKey(suggestion);
        const decision = decisions.get(key);

        const originalWord = originalText.slice(
            suggestion.start,
            suggestion.end
        );

        if (
            decision &&
            decision.action === "accept"
        ) {
            result += preserveCase(
                originalWord,
                decision.replacement
            );
        } else {
            result += originalWord;
        }

        position = suggestion.end;
    }

    result += originalText.slice(position);

    return result;
}

// ---------------------------------------------------------------------------
// Corrected text preview
// ---------------------------------------------------------------------------

function renderCorrectedPreview() {
    correctedPreview.textContent = buildCorrectedText();
    copyButton.disabled = false;
}

// ---------------------------------------------------------------------------
// Copy corrected text
// ---------------------------------------------------------------------------

async function copyCorrectedText() {
    const text = buildCorrectedText();

    if (!text) {
        return;
    }

    try {
        await navigator.clipboard.writeText(text);
        setStatus("Corrected text copied.");

    } catch (error) {
        setStatus(
            "Unable to copy automatically. " +
            "Please select and copy the preview text."
        );
    }
}

// ---------------------------------------------------------------------------
// Reset application
// ---------------------------------------------------------------------------

function resetApplication() {
    if (requestController) {
        requestController.abort();
        requestController = null;
    }

    inputText.value = "";
    clearResults();
    checkButton.disabled = false;
    setStatus("");
}

// ---------------------------------------------------------------------------
// Event listeners
// ---------------------------------------------------------------------------

checkButton.addEventListener("click", checkSpelling);
resetButton.addEventListener("click", resetApplication);
copyButton.addEventListener("click", copyCorrectedText);

// Initial state.
copyButton.disabled = true;

