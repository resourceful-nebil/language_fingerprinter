import streamlit as st
from model import load_model, predict_language

# Page configuration
st.set_page_config(
    page_title="🌍 Language Fingerprinter",
    page_icon="🌍",
    layout="centered"
)

# Load model and vectorizer once
@st.cache_resource
def get_model():
    return load_model()

model, vectorizer = get_model()

# Header
st.title("🌍 Language Fingerprinter")
st.markdown("""
This app identifies the language of a sentence using **Character N-grams** and a **Naive Bayes** classifier.
It captures unique letter patterns (like 'th' in English or 'sch' in German) to determine the linguistic fingerprint.
""")

# Main input area
st.subheader("Detect Language")
user_input = st.text_area(
    "Enter a sentence or paragraph:",
    value=st.session_state.get("user_input", ""),
    placeholder="e.g., Je suis très content de te voir",
    height=150
)

if st.button("Detect Fingerprint"):
    if user_input.strip():
        with st.spinner("Analyzing linguistic patterns..."):
            code, full_name = predict_language(user_input, model, vectorizer)
            
            st.success(f"**Predicted Language:** {full_name} ({code})")
            
            # Show a small explanation
            st.info(f"The model detected patterns characteristic of {full_name} based on character sequences.")
    else:
        st.warning("Please enter some text to analyze.")

# Footer/Sidebar info
st.sidebar.title("About the Project")
st.sidebar.info("""
**Dataset:** Hugging Face `papluca/language-identification`
**Method:** Character Bigrams & Trigrams
**Algorithm:** Multinomial Naive Bayes

Each language has a unique 'fingerprint' of letter combinations. Character n-grams allow the model to be robust even with short texts or minor spelling errors.
""")

st.sidebar.subheader("Demo Examples")
example_texts = {
    "French": "Je vais à l’université demain",
    "Spanish": "Hola, ¿cómo estás hoy?",
    "German": "Das ist ein wunderbares Projekt",
    "Italian": "La vita è bella e piena di sorprese"
}

for lang, text in example_texts.items():
    if st.sidebar.button(f"Try {lang}"):
        # Note: This is a simple way to fill the text area in Streamlit
        st.session_state["user_input"] = text
        st.rerun()

# Handling the session state for demo examples
if "user_input" in st.session_state:
    # This is a trick to update the text area if a button was clicked
    # but the text area is usually defined after the button in the code flow
    # So we might need to rerun or use session_state properly
    pass
