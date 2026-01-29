import streamlit as st
from model import load_model, predict_language

import pandas as pd
import plotly.express as px

# Page metadata and layout configuration
st.set_page_config(
    page_title="🌍 Language Fingerprinter",
    page_icon="🌍",
    layout="wide"
)

@st.cache_resource
def get_model():
    """Caching the model ensures it is only loaded into memory once."""
    return load_model()

model, vectorizer = get_model()

# User Interface Header
st.title("🌍 Language Fingerprinter")
st.markdown("""
Identify the language of any text using **Character N-grams** and **Linguistic Fingerprinting**.
This approach identifies languages by their unique statistical distributions of letter patterns.
""")

# Input section
st.subheader("Detect Language")
user_input = st.text_area(
    "Enter text to analyze:",
    value=st.session_state.get("user_input", ""),
    placeholder="e.g., Bonjour, comment ça va?",
    height=150
)

if st.button("Identify Language"):
    if user_input.strip():
        with st.spinner("Analyzing character distributions..."):
            results = predict_language(user_input, model, vectorizer)
            
            # 1. Main Result
            st.success(f"**Predicted Language:** {results['prediction_name']} ({results['prediction_code']})")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # 2. Probability Distribution (Enhancement #2)
                st.subheader("Top Candidates")
                prob_df = pd.DataFrame(results['probability_dist'], columns=['Language', 'Probability'])
                fig = px.bar(prob_df, x='Probability', y='Language', orientation='h',
                             title="Confidence Score", 
                             color='Probability',
                             color_continuous_scale='Viridis')
                fig.update_layout(yaxis={'categoryorder':'total ascending'}, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # 3. Detected Fingerprint (Enhancement #1)
                st.subheader("Detected Fingerprint")
                st.write("Most frequent n-grams found in your text:")
                ngram_df = pd.DataFrame(results['detected_ngrams'], columns=['N-gram', 'Frequency'])
                st.table(ngram_df)
                
            st.info(f"The model is {results['probability_dist'][0][1]*100:.1f}% confident this is {results['prediction_name']}.")
    else:
        st.warning("Please enter some text to proceed.")

# Sidebar Information
st.sidebar.title("Technical Overview")
st.sidebar.info("""
- **Dataset:** `papluca/language-identification` (Hugging Face)
- **Features:** Character-level Bigrams & Trigrams
- **Model:** Multinomial Naive Bayes

By analyzing 2-3 letter sequences instead of whole words, the model remains robust against typos and works efficiently on short sentences.
""")

st.sidebar.subheader("Demo Samples")
examples = {
    "French": "Je vais à l’université demain",
    "Spanish": "Hola, ¿cómo estás hoy?",
    "German": "Das ist ein wunderbares Projekt",
    "Italian": "La vita è bella e piena di sorprese"
}

for lang, text in examples.items():
    if st.sidebar.button(f"Load {lang}"):
        st.session_state["user_input"] = text
        st.rerun()
