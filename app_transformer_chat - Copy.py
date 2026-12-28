
# ==========================================================================
# Medicine Recommendation System — Streamlit Web Interface
# CS619 Final Project (Spring 2026)
# Run with:  streamlit run app.py
# ==========================================================================
import os, re, json, pickle, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from tensorflow import keras

# Hugging Face Transformer NLP layer
from transformer_nlp import MODEL_NAME, extract_transformer_symptoms, load_transformer

MODEL_DIR, DATA_DIR = "models", "datasets"

st.set_page_config(page_title="Medicine Recommendation System",
                   page_icon="💊", layout="wide")

# ---------------------------------------------------------------- styling
st.markdown("""
<style>
  .main-title  {font-size:2.1rem;font-weight:800;color:#0e5c63;margin-bottom:0}
  .sub-title   {color:#5b6b70;margin-top:.2rem;font-size:1rem}
  .result-box  {background:#f2f9f9;border-left:6px solid #0e9aa7;
                padding:1.1rem 1.3rem;border-radius:8px;margin:.6rem 0}
  .warn-box    {background:#fff6e8;border-left:6px solid #f0a202;
                padding:.7rem 1rem;border-radius:6px;margin:.4rem 0;font-size:.9rem}
  .med-row     {background:#ffffff;border:1px solid #e3e9ea;border-radius:8px;
                padding:.7rem .9rem;margin-bottom:.5rem}
  .disclaimer  {background:#fdecec;border-left:6px solid #d64545;
                padding:.8rem 1rem;border-radius:6px;font-size:.87rem}
</style>""", unsafe_allow_html=True)

DISCLAIMER = ('**Disclaimer.** This system is developed as part of the CS619 Final Year Project and is intended for academic and research purposes. It is **not a medical device** and its output is **not medical advice**. Always consult a qualified healthcare professional before taking any medicine.')

WELCOME_MESSAGE = """👋 Hello! I’m MediSense AI.

How have you been feeling lately? If you’re feeling unwell, you’re in the right place.

Simply tell me what you’ve been experiencing in your own words, such as “I’ve been having a cough, fever, and feeling very tired.”

I’ll analyse the symptoms you describe and provide a possible health condition along with relevant information based on the system’s trained models.

So, what symptoms are you experiencing?"""

@st.cache_resource(show_spinner="Loading Hugging Face Transformer…")
def load_hf_transformer():
    """Load the pretrained Hugging Face biomedical NER Transformer once."""
    return load_transformer()


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading trained models…")
def load_artefacts():
    def pkl(name):
        with open(os.path.join(MODEL_DIR, name), "rb") as f:
            return pickle.load(f)
    model   = keras.models.load_model(os.path.join(MODEL_DIR, "dl_model.keras"))
    metrics = json.load(open(os.path.join(MODEL_DIR, "metrics.json")))
    return {
        "model"      : model,
        "rf"         : pkl("rf_model.pkl"),
        "symptoms"   : pkl("symptom_columns.pkl"),
        "classes"    : pkl("disease_classes.pkl"),
        "kb"         : pkl("knowledge_base.pkl"),
        "hallmark"   : pkl("hallmark.pkl"),
        "severity"   : pkl("severity_map.pkl"),
        "metrics"    : metrics,
    }

@st.cache_data(show_spinner=False)
def load_dataset():
    return pd.read_csv(os.path.join(DATA_DIR, "cleaned_training.csv"))

try:
    A = load_artefacts()
except Exception as exc:
    st.error(f"Could not load the trained artefacts from `{MODEL_DIR}/`.\n\n"
             f"Please run **Medicine_Recommendation_System.ipynb** first "
             f"(it trains the models and writes this folder).\n\nDetails: {exc}")
    st.stop()

SYMPTOM_COLUMNS = A["symptoms"]; DISEASE_CLASSES = A["classes"]
KB = A["kb"]; HALLMARK = A["hallmark"]; SEVERITY_MAP = A["severity"]

# ---------------------------------------------------------------- engine
POSITION_DECAY, TOP_K = 0.25, 3

INTERACTION_RULES = {
    "peptic ulcer disease": ["ibuprofen","aspirin","nsaid","naproxen","diclofenac"],
    "hypertension"        : ["decongestant","pseudoephedrine","nsaid","ibuprofen"],
    "diabetes"            : ["corticosteroid","prednisone","cough syrup","steroid"],
    "chronic cholestasis" : ["paracetamol","acetaminophen","statin"],
    "hepatitis b"         : ["paracetamol","acetaminophen","statin"],
    "hepatitis c"         : ["paracetamol","acetaminophen","statin"],
    "jaundice"            : ["paracetamol","acetaminophen"],
    "aids"                : ["immunosuppressant","corticosteroid"],
    "bronchial asthma"    : ["aspirin","beta blocker","nsaid","ibuprofen"],
    "heart attack"        : ["nsaid","ibuprofen","decongestant"],
}
PREFERENCE_RULES = {
    "Avoid antibiotics unless essential": ["cillin","mycin","cycline","floxacin",
                                           "antibiotic","cephalosporin","metronidazole"],
    "Avoid steroids"                    : ["steroid","prednisone","cortico","dexamethasone"],
    "Prefer over-the-counter only"      : ["injection","immunotherapy","chemotherapy",
                                           "antiviral","insulin","surgery"],
    "Avoid NSAIDs"                      : ["ibuprofen","aspirin","naproxen","nsaid","diclofenac"],
}

def canonical(t):
    t = re.sub(r"[^a-z0-9\s()]", " ", str(t).lower().strip())
    return re.sub(r"\s+", " ", t).strip()

def severity_score(sym):
    w = [SEVERITY_MAP.get(s, 0) for s in sym]; w = [x for x in w if x > 0]
    return round(float(np.mean(w)), 2) if w else 0.0

def urgency_band(s):
    if s >= 5.0: return "HIGH — seek medical attention promptly", "#d64545"
    if s >= 3.5: return "MODERATE — consult a doctor soon", "#f0a202"
    return "LOW — self-care may be sufficient", "#2a9d8f"

def safety_flags(med, history, conditions, prefs):
    flags, m = [], med.lower()
    for item in list(history) + list(conditions):
        for trig in INTERACTION_RULES.get(canonical(item), []):
            if trig in m:
                flags.append(f"May be unsuitable with **{item}**"); break
    for p in prefs:
        if any(t in m for t in PREFERENCE_RULES.get(p, [])):
            flags.append(f"Conflicts with your preference: *{p}*")
    return sorted(set(flags))

def extract_symptoms_with_transformer(user_text):
    """Use the Hugging Face Transformer first, with safe lexical fallback."""
    if not str(user_text).strip():
        return {"symptoms": [], "entities": [], "matches": [], "transformer_used": False, "error": None}

    try:
        # Route through Streamlit's resource cache so the large Transformer is
        # loaded only once during a Streamlit session.
        load_hf_transformer()
        out = extract_transformer_symptoms(user_text, SYMPTOM_COLUMNS)
        out["transformer_used"] = True
        out["error"] = None
        return out
    except Exception as exc:
        # The existing project must remain usable if the first-run Transformer
        # download/dependencies are unavailable.
        return {"symptoms": [], "entities": [], "matches": [],
                "transformer_used": False, "error": str(exc)}


def extract_symptoms_lexical(user_text):
    """Fallback matching for known symptom names/phrases."""
    text = canonical(user_text)
    found = []
    for symptom in SYMPTOM_COLUMNS:
        readable = symptom.replace("_", " ").lower()
        if readable in text:
            found.append(symptom)

    aliases = {
        "shivering": ["shivering", "shiver", "shivering chills"],
        "chills": ["chills", "chill"],
        "high_fever": ["high fever", "very high fever"],
        "mild_fever": ["mild fever", "low fever"],
        "continuous_sneezing": ["continuous sneezing", "constant sneezing"],
        "cough": ["cough", "coughing"],
        "headache": ["headache", "head pain"],
        "stomach_pain": ["stomach pain", "stomach ache"],
        "vomiting": ["vomiting", "throwing up"],
        "fatigue": ["fatigue", "tired", "tiredness"],
        "restlessness": ["restlessness", "restless"],
        "cold_hands_and_feets": ["cold hands and feet", "cold hands", "cold feet"],
    }
    for symptom, words in aliases.items():
        if symptom in SYMPTOM_COLUMNS and any(word in text for word in words):
            found.append(symptom)
    return list(dict.fromkeys(found))


def recommend(symptoms, history, conditions, prefs):
    vec = np.zeros(len(SYMPTOM_COLUMNS), dtype=np.float32)
    matched = []
    for s in symptoms:
        if s in SYMPTOM_COLUMNS:
            vec[SYMPTOM_COLUMNS.index(s)] = 1.0; matched.append(s)
    if not matched:
        return None

    probs = A["model"].predict(vec.reshape(1, -1), verbose=0)[0]
    order = probs.argsort()[::-1][:TOP_K]
    diffs = [{"disease": DISEASE_CLASSES[i],
              "confidence": round(float(probs[i]) * 100, 2)} for i in order]
    predicted, confidence = diffs[0]["disease"], diffs[0]["confidence"]

    scores, prov = {}, {}
    for c in diffs:
        p = c["confidence"] / 100.0
        for i, med in enumerate(KB.get(c["disease"], {}).get("medications", [])):
            scores[med] = scores.get(med, 0.0) + p * (1.0 / (1.0 + POSITION_DECAY * i))
            prov.setdefault(med, []).append(c["disease"])
    total = sum(scores.values()) or 1.0
    ranked = [{"rank": r, "medicine": m, "score": round(s / total * 100, 2),
               "indicated_for": sorted(set(prov[m])),
               "warnings": safety_flags(m, history, conditions, prefs)}
              for r, (m, s) in enumerate(sorted(scores.items(), key=lambda kv: -kv[1]), 1)]

    hall = HALLMARK.get(predicted, [])
    overlap = [s for s in matched if s in hall]
    expl = (f"{len(overlap)} of your {len(matched)} reported symptom(s) "
            f"({', '.join(s.replace('_',' ') for s in overlap[:5]) or 'none directly'}) "
            f"are hallmark indicators of **{predicted}**. "
            f"The model assigns this condition **{confidence:.1f}%** confidence.")
    if confidence < 60:
        expl += " Confidence is moderate — review the alternative conditions below."

    sev = severity_score(matched)
    info = KB.get(predicted, {})
    return {"predicted": predicted, "confidence": confidence, "differentials": diffs,
            "matched": matched, "severity": sev, "urgency": urgency_band(sev),
            "explanation": expl, "description": info.get("description", ""),
            "ranked": ranked, "precautions": info.get("precautions", []),
            "diet": info.get("diet", []), "workout": info.get("workout", [])}

# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("## 🤖 MediSense AI")
st.sidebar.caption("CS619 Final Project · Spring 2026")
page = st.sidebar.radio("Navigate to",
                        ["💬 AI Chat", "📊 Dataset Preview", "📈 Model Evaluation",
                         "ℹ️ About"])
st.sidebar.markdown("---")
st.sidebar.metric("Conditions covered", len(DISEASE_CLASSES))
st.sidebar.metric("Symptoms supported", len(SYMPTOM_COLUMNS))
st.sidebar.metric("Model accuracy", f"{A['metrics']['dl_test_accuracy']*100:.1f}%")

# ================================================================ PAGE 1
if page == "💬 AI Chat":
    st.markdown('<p class="main-title">🤖 MediSense AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Conversational symptom analysis powered by a Hugging Face biomedical Transformer + the project\'s trained DNN.</p>', unsafe_allow_html=True)
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)

    # ----------------------------- session state
    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": WELCOME_MESSAGE,
        }]

    # ----------------------------- profile controls
    with st.sidebar.expander("👤 Health Profile", expanded=False):
        history = st.multiselect("Past medical history", options=DISEASE_CLASSES,
                                 placeholder="Previously diagnosed conditions")
        conditions = st.multiselect("Current / existing conditions", options=DISEASE_CLASSES,
                                    placeholder="Existing conditions")
        prefs = st.multiselect("Preferences", options=list(PREFERENCE_RULES.keys()),
                               placeholder="Anything you want to avoid")
        top_n = st.slider("Medicines to display", 3, 12, 6)

    # ----------------------------- Transformer status
    with st.sidebar.expander("🧠 AI Model", expanded=True):
        st.caption(f"Hugging Face Transformer: `{MODEL_NAME}`")
        st.caption("Task: biomedical named-entity recognition (NER)")
        st.caption("Disease classifier: existing Keras DNN")
        if st.button("Load Transformer", use_container_width=True):
            try:
                with st.spinner("Downloading/loading Transformer for first use…"):
                    load_hf_transformer()
                st.success("Transformer loaded successfully.")
            except Exception as exc:
                st.error(str(exc))

    # ----------------------------- chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)

    user_text = st.chat_input("Describe your symptoms in natural language…")

    if user_text:
        st.session_state.messages.append({"role": "user", "content": user_text})
        with st.chat_message("user"):
            st.markdown(user_text)

        with st.chat_message("assistant"):
            with st.spinner("Understanding your message…"):
                tr = extract_symptoms_with_transformer(user_text)
                lexical = extract_symptoms_lexical(user_text)
                detected = list(dict.fromkeys(tr["symptoms"] + lexical))

                if not detected:
                    if tr["error"]:
                        st.warning("The Transformer could not be loaded, and no known symptom phrase was recognised.")
                        st.caption("Model loading details are shown in the sidebar.")
                    else:
                        st.warning("I could not map your message to the project's supported symptom features. Try naming the symptoms more directly.")
                    reply = "I couldn't recognise a supported symptom from that message yet. Please describe one or more symptoms clearly."
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                else:
                    res = recommend(detected, history, conditions, prefs)
                    if res is None:
                        reply = "I recognised text, but could not create a valid symptom vector. Please try again."
                        st.error(reply)
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    else:
                        # NLP trace — useful for the viva/demo because it visibly
                        # shows that the Hugging Face Transformer is being used.
                        if tr["transformer_used"] and tr["matches"]:
                            with st.expander("🧠 Transformer understanding", expanded=False):
                                st.write("Biomedical entities detected:")
                                st.dataframe(
                                    pd.DataFrame(tr["entities"]),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                                st.write("Mapped entities → project symptoms:")
                                st.dataframe(
                                    pd.DataFrame(tr["matches"]),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                        elif tr["error"]:
                            st.caption("Transformer unavailable on this run; lexical symptom matching was used as fallback.")

                        st.markdown(f"### 🩺 Preliminary model result: **{res['predicted']}**")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Confidence", f"{res['confidence']:.1f}%")
                        c2.metric("Symptoms recognised", len(res["matched"]))
                        c3.metric("Severity", f"{res['severity']} / 7")

                        band, colour = res["urgency"]
                        st.markdown(
                            f"<div class='result-box'><b style='color:{colour}'>{band}</b></div>",
                            unsafe_allow_html=True,
                        )
                        st.progress(min(res["confidence"] / 100, 1.0),
                                    text=f"DNN confidence {res['confidence']:.1f}%")

                        st.markdown("#### 🧠 Why this result")
                        st.info(res["explanation"])

                        st.markdown("#### 💊 Ranked suggestions from the project knowledge base")
                        for m in res["ranked"][:top_n]:
                            cc1, cc2 = st.columns([4, 1])
                            cc1.markdown(
                                f"**{m['rank']}. {m['medicine']}**  \n"
                                f"<span style='color:#5b6b70;font-size:.85rem'>"
                                f"Indicated for: {', '.join(m['indicated_for'])}</span>",
                                unsafe_allow_html=True,
                            )
                            cc2.markdown(
                                f"<div style='text-align:right;font-weight:700;color:#0e9aa7'>"
                                f"{m['score']:.1f}%</div>", unsafe_allow_html=True,
                            )
                            st.progress(min(m["score"] / 100 * 3, 1.0))
                            for w in m["warnings"]:
                                st.markdown(f"<div class='warn-box'>⚠️ {w}</div>", unsafe_allow_html=True)

                        with st.expander("🔎 Alternative conditions", expanded=False):
                            st.dataframe(
                                pd.DataFrame(res["differentials"])
                                .rename(columns={"disease": "Condition", "confidence": "Confidence (%)"}),
                                hide_index=True,
                                use_container_width=True,
                            )

                        t1, t2, t3 = st.tabs(["🛡️ Precautions", "🥗 Diet", "🏃 Lifestyle"])
                        t1.write("\n".join(f"- {p}" for p in res["precautions"]) or "—")
                        t2.write("\n".join(f"- {d}" for d in res["diet"]) or "—")
                        t3.write("\n".join(f"- {w}" for w in res["workout"]) or "—")
                        st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)

                        # Persist a compact assistant message in history. Detailed
                        # result components above remain visible for the current run.
                        summary = (
                            f"I recognised {len(res['matched'])} supported symptom(s). "
                            f"The DNN's top prediction is **{res['predicted']}** "
                            f"with **{res['confidence']:.1f}%** confidence. "
                            f"See the expanded result above for the model explanation and project knowledge-base output."
                        )
                        st.session_state.messages.append({"role": "assistant", "content": summary})

# ================================================================ PAGE 2
elif page == "📊 Dataset Preview":
    st.markdown('<p class="main-title">📊 Dataset Preview</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">The cleaned, pre-processed dataset used to train the '
                'recommendation models.</p>', unsafe_allow_html=True)

    df = load_dataset()
    m = A["metrics"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records", m["n_records"])
    k2.metric("Symptom features", m["n_features"])
    k3.metric("Disease classes", m["n_classes"])
    k4.metric("Train / Test", f"{m['train_size']} / {m['test_size']}")

    st.markdown("#### Sample records")
    sym_cols = [c for c in df.columns
                if c not in ("prognosis", "disease_key", "symptom_count", "severity_score")]
    preview = pd.DataFrame({
        "Disease": df["prognosis"],
        "Symptoms present": [", ".join(c.replace("_", " ") for c in sym_cols if r[c] == 1)
                             for _, r in df.iterrows()],
        "Symptom count": df["symptom_count"],
        "Severity score": df["severity_score"],
    })
    st.dataframe(preview.head(50), use_container_width=True, hide_index=True)

    st.markdown("#### Records per disease class")
    st.bar_chart(df["prognosis"].value_counts())

    st.markdown("#### 20 most frequent symptoms")
    freq = df[sym_cols].sum().sort_values(ascending=False).head(20)
    freq.index = [i.replace("_", " ").title() for i in freq.index]
    st.bar_chart(freq)

    with st.expander("Show the raw encoded matrix (first 20 rows)"):
        st.dataframe(df.head(20), use_container_width=True)

# ================================================================ PAGE 3
elif page == "📈 Model Evaluation":
    st.markdown('<p class="main-title">📈 Model Evaluation Results</p>',
                unsafe_allow_html=True)
    m = A["metrics"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Best model", m["best_model"])
    c2.metric("Test accuracy", f"{m['dl_test_accuracy']*100:.2f}%")
    c3.metric("Epochs trained", m["epochs_trained"])

    st.markdown("#### Model leaderboard")
    lb = pd.DataFrame(m["leaderboard"])
    num = [c for c in lb.columns if c != "Model"]
    for c in num:
        lb[c] = pd.to_numeric(lb[c], errors="coerce")
    st.dataframe(lb.round(4), use_container_width=True, hide_index=True)

    st.markdown("#### Deep-learning training history")
    hist = pd.DataFrame(m["history"])
    cc1, cc2 = st.columns(2)
    with cc1:
        st.caption("Accuracy per epoch")
        st.line_chart(hist[[c for c in hist.columns if "accuracy" in c]])
    with cc2:
        st.caption("Loss per epoch")
        st.line_chart(hist[[c for c in hist.columns if c.endswith("loss")]])

    for img, cap in [("confusion_matrix.png", "Confusion matrix (test set)"),
                     ("dataset_overview.png", "Dataset visual summary")]:
        p = os.path.join(MODEL_DIR, img)
        if os.path.exists(p):
            st.markdown(f"#### {cap}")
            st.image(p, use_container_width=True)

    st.markdown("#### Per-class classification report")
    rep = pd.DataFrame(m["classification_report"]).T
    st.dataframe(rep.round(3), use_container_width=True)

# ================================================================ PAGE 4
else:
    st.markdown('<p class="main-title">ℹ️ About this Project</p>', unsafe_allow_html=True)
    st.markdown("""
**Medicine Recommendation System**

| | |
|---|---|
| **Course** | CS619 Final Project, Spring 2026 |
| **Domain** | Machine Learning, Deep Learning, Web Application |
| **Supervisor** | Dr. Mushtaq Hussain |
| **Student** | Kiran — BC230206961 |

**How it works**

1. The user describes symptoms in natural language through the chat interface.
2. A pretrained Hugging Face biomedical Transformer performs biomedical named-entity recognition and extracts relevant entities.
3. Recognised symptom entities are mapped to the project's existing binary symptom features.
4. A Keras deep neural network outputs a probability distribution over the disease classes.
3. The top-3 candidate conditions are pulled from the knowledge base and their medicines are
   scored by `P(disease) × position weight`, then aggregated and normalised into a ranked list.
4. Each medicine is cross-checked against the patient's history, existing conditions and
   stated preferences, and any conflict is flagged.
6. The prediction is explained by matching the entered symptoms against the hallmark symptoms
   of the predicted condition.

**Technology stack** — Python, Pandas, NumPy, Scikit-learn, TensorFlow/Keras, Hugging Face Transformers,
PyTorch (Transformer backend), Matplotlib/Seaborn, Streamlit, Jupyter Notebook.

**Hugging Face Transformer** — `d4data/biomedical-ner-all` (DistilBERT-based biomedical NER model).

**Dataset** — [Medicine Recommendation System Dataset (Kaggle)](https://www.kaggle.com/datasets/noorsaeed/medicine-recommendation-system-dataset)
    """)
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
