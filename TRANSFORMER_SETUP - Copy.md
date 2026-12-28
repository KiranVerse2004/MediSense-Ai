# Hugging Face Transformer Integration

## What was added

The project now includes a real Hugging Face Transformer NLP layer:

- **Model:** `d4data/biomedical-ner-all`
- **Architecture:** DistilBERT-based biomedical Named Entity Recognition (NER)
- **Task:** extract biomedical entities from the user's natural-language symptom message
- **Integration:** `transformer_nlp.py`
- **Application:** `app.py`

The existing Keras DNN remains the disease classifier. The Transformer is used before the DNN to understand free-text input and map recognised symptom entities to the project's existing symptom features.

## New data flow

```text
User natural-language message
        ↓
Hugging Face Biomedical Transformer (NER)
        ↓
Biomedical entities / symptom-like entities
        ↓
Mapping to the project's known 131 symptom features
        ↓
131-dimensional binary symptom vector
        ↓
Existing Keras DNN
        ↓
Disease probabilities / top-3 conditions
        ↓
Existing knowledge base + ranking + safety rules
        ↓
Chat-style Streamlit output
```

## First run

The first time the Transformer is used, Hugging Face downloads the model files into the local Hugging Face cache. Internet access is required for this first download. Later runs reuse the cached files.

From the activated virtual environment:

```bash
pip install -r requirements.txt
streamlit run app.py
```

If the environment already has the old dependencies installed, run:

```bash
pip install transformers torch
```

Then restart Streamlit.

## Viva explanation

**Q: Which Transformer did you use?**

> We integrated `d4data/biomedical-ner-all`, a DistilBERT-based biomedical Named Entity Recognition Transformer from Hugging Face. It is used as the NLP layer to identify biomedical entities from free-text symptom descriptions.

**Q: Why did you use a Transformer?**

> The original system expected structured symptom selections. The Transformer allows the chatbot interface to understand natural-language symptom descriptions and extract biomedical information before passing the recognised symptoms to our existing disease-classification model.

**Q: Is the Transformer predicting the disease?**

> No. The Transformer performs the NLP/NER step. Our trained Keras DNN remains responsible for disease classification. This separates language understanding from the final tabular disease classifier.

**Q: Is it fine-tuned by us?**

> In this prototype, we use a pretrained Hugging Face biomedical NER Transformer for inference. We did not claim to fine-tune it on our small 304-record disease dataset. The recognised entities are mapped to our existing symptom vocabulary.

**Q: Why not replace the DNN completely?**

> Our existing DNN is designed for the 131 binary symptom features and 41 disease classes. Replacing it with an unrelated pretrained NLP model would not directly solve the same tabular classification problem. Therefore, the Transformer is used where it is appropriate: natural-language understanding.

## Important technical honesty

The Transformer is a **pretrained NER model**, not ChatGPT/Gemini and not a generative chatbot. The Streamlit interface is conversational, while the actual intelligence is a pipeline combining Transformer-based NLP, the project's trained DNN, and the existing recommendation knowledge base.
