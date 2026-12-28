 # MediSense AI — Intelligent Healthcare Assistance System

**CS619 Final Year Project | BS Information Technology**

MediSense AI is an AI-powered healthcare assistance application designed to help users understand possible health conditions based on their reported symptoms. It combines machine learning, symptom analysis, and an interactive conversational interface to provide disease predictions, relevant medicine information, and health-related guidance.

The system aims to make preliminary health information more accessible through an interactive and user-friendly web application.

## Project Overview

MediSense AI processes user-reported symptoms and uses trained machine learning models and a medical knowledge base to generate relevant predictions and recommendations.

The application provides an interactive experience through a Streamlit-based interface, allowing users to enter symptoms, explore results, and access different sections of the system.

## Key Features

- **AI-Based Symptom Analysis:** Processes user-reported symptoms to identify relevant health conditions.
- **Disease Prediction:** Uses trained machine learning models to predict possible conditions.
- **Medicine Recommendations:** Provides relevant medicine information based on the system's recommendation logic.
- **Confidence Scores:** Displays prediction confidence to help users interpret model outputs.
- **Interactive Healthcare Assistant:** Provides a conversational interface for user interaction.
- **Severity Assessment:** Evaluates symptom severity and provides an indication of urgency.
- **Dataset Preview:** Allows users to explore the dataset used in the project.
- **Model Evaluation:** Provides access to model performance and evaluation information.
- **User-Friendly Interface:** Built with Streamlit for accessible and interactive use.

## Technologies Used

- Python
- Machine Learning
- Deep Learning
- Natural Language Processing
- Streamlit
- TensorFlow / Keras
- Scikit-learn
- Pandas
- NumPy
- SQLite

## Project Structure

The project is organized into separate modules for application functionality, symptom processing, recommendation logic, model integration, and supporting resources.

Main components include:

- `app.py` — Main Streamlit application.
- `transformer_nlp.py` — Transformer-based NLP functionality.
- `models/` — Trained models and supporting model resources.
- `datasets/` — Dataset files used by the system.
- `requirements.txt` — Required Python dependencies.

## Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/KiranVerse2004/MediSense-Ai.git
```

**2. Open the project directory**

```bash
cd MediSense-Ai
```

**3. Install the dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

The application will open in your browser.

## Project Demonstration

A demonstration video of MediSense AI is available here:

[Watch the MediSense AI Demo](ADD_YOUR_VIDEO_LINK_HERE)

## Project Status

**Completed — Final Year Project**

Developed as part of the BS Information Technology degree program under the CS619 Final Year Project course.

## Disclaimer

MediSense AI is an academic project developed for educational and demonstration purposes. Its predictions and recommendations are informational only and must not be considered a medical diagnosis or a substitute for professional medical advice. Always consult a qualified healthcare professional before making decisions about medicines or treatment.
