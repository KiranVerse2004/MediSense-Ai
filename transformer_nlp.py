"""
Hugging Face Transformer layer for the Medicine Recommendation System.

Purpose:
- Understand free-text symptom descriptions using a pretrained biomedical
  Named Entity Recognition (NER) Transformer from Hugging Face.
- Extract biomedical entities, especially SIGN/SYMPTOM-like entities.
- Map extracted text back to the project's existing 131 symptom features.

The Transformer is an NLP layer; the existing Keras DNN remains the disease
classification model. This keeps the original trained classifier intact while
adding a real Transformer-based natural-language interface.
"""

import re
from difflib import SequenceMatcher

MODEL_NAME = "d4data/biomedical-ner-all"

# Lazy imports: the Streamlit app can still show a useful error if the optional
# Transformer dependencies have not been installed yet.
_pipeline = None
_load_error = None


def _canonical(text):
    text = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


def load_transformer():
    """Load the Hugging Face biomedical NER Transformer once and cache it."""
    global _pipeline, _load_error
    if _pipeline is not None:
        return _pipeline
    if _load_error is not None:
        raise RuntimeError(_load_error)

    try:
        from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
        _pipeline = pipeline(
            "token-classification",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy="simple",
            device=-1,
        )
        return _pipeline
    except Exception as exc:
        _load_error = (
            f"Could not load Hugging Face Transformer '{MODEL_NAME}'. "
            f"Install the Transformer dependencies and ensure the first-run "
            f"download is allowed. Details: {exc}"
        )
        raise RuntimeError(_load_error) from exc


def _normalise_for_match(text):
    text = _canonical(text).replace("_", " ")
    return text


def _match_score(entity_text, symptom):
    """Return a simple lexical similarity score for mapping NER text to a feature."""
    entity = _normalise_for_match(entity_text)
    feature = _normalise_for_match(symptom)
    if not entity or not feature:
        return 0.0
    if entity == feature or entity in feature or feature in entity:
        return 1.0

    e_tokens = set(entity.split())
    f_tokens = set(feature.split())
    overlap = len(e_tokens & f_tokens) / max(1, len(e_tokens | f_tokens))
    sequence = SequenceMatcher(None, entity, feature).ratio()
    return max(overlap, sequence * 0.85)


def extract_transformer_symptoms(text, symptom_columns, threshold=0.60):
    """
    Extract biomedical entities and map them to the project's known symptoms.

    Returns:
        {
          "entities": [{"text": ..., "label": ..., "score": ...}],
          "symptoms": [known symptom feature names],
          "matches": [{"entity": ..., "symptom": ..., "score": ...}]
        }
    """
    if not str(text).strip():
        return {"entities": [], "symptoms": [], "matches": []}

    ner = load_transformer()
    raw_entities = ner(str(text))

    entities = []
    for item in raw_entities:
        label = str(item.get("entity_group", item.get("entity", "")))
        entity_text = str(item.get("word", "")).strip()
        score = float(item.get("score", 0.0))
        if entity_text:
            entities.append({"text": entity_text, "label": label, "score": round(score, 4)})

    # Prefer symptom/sign entities, but allow disease entities as a secondary
    # semantic signal. We only map to an existing symptom feature, never invent
    # a new feature.
    preferred = [
        e for e in entities
        if "sign_symptom" in e["label"].lower()
        or "symptom" in e["label"].lower()
    ]
    candidates = preferred or entities

    matches = []
    found = []
    for entity in candidates:
        best_symptom = None
        best_score = 0.0
        for symptom in symptom_columns:
            score = _match_score(entity["text"], symptom)
            if score > best_score:
                best_score = score
                best_symptom = symptom
        if best_symptom is not None and best_score >= threshold:
            matches.append({
                "entity": entity["text"],
                "symptom": best_symptom,
                "score": round(best_score, 3),
                "ner_label": entity["label"],
            })
            if best_symptom not in found:
                found.append(best_symptom)

    return {"entities": entities, "symptoms": found, "matches": matches}
