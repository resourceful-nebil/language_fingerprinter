import joblib
import os
import requests
from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Constants
MODEL_PATH = "model.joblib"
VECTORIZER_PATH = "vectorizer.joblib"
DATASET_NAME = "papluca/language-identification"

# Optional: URLs for pre-trained model binaries in GitHub Releases
MODEL_URL = "" 
VECTORIZER_URL = ""

# ISO 639-1 code to Language Name mapping
LANG_MAP = {
    'ar': 'Arabic', 'bg': 'Bulgarian', 'de': 'German', 'el': 'Greek',
    'en': 'English', 'es': 'Spanish', 'fr': 'French', 'hi': 'Hindi',
    'it': 'Italian', 'ja': 'Japanese', 'nl': 'Dutch', 'pl': 'Polish',
    'pt': 'Portuguese', 'ru': 'Russian', 'sw': 'Swahili', 'th': 'Thai',
    'tr': 'Turkish', 'ur': 'Urdu', 'vi': 'Vietnamese', 'zh': 'Chinese'
}

def download_file(url, destination):
    """
    Downloads a binary file from a given URL to a destination path.
    Used for retrieving pre-trained models from GitHub Releases.
    """
    if not url:
        return False
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(destination, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"Error downloading {destination}: {e}")
        return False

def train_model():
    """
    Loads the papluca/language-identification dataset, vectorizes text using 
    character-level bigrams and trigrams, and trains a Multinomial Naive Bayes classifier.
    The resulting model and vectorizer are saved as .joblib files.
    """
    dataset = load_dataset(DATASET_NAME)
    
    train_texts = dataset["train"]["text"]
    train_labels = dataset["train"]["labels"]
    
    # Character-level n-grams capture morphological patterns specific to each language.
    vectorizer = CountVectorizer(analyzer="char", ngram_range=(2, 3))
    X_train = vectorizer.fit_transform(train_texts)
    y_train = train_labels
    
    # Naive Bayes is highly efficient for frequency-based feature vectors.
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    
    return model, vectorizer

def load_model():
    """
    Attempts to load the model and vectorizer from local storage.
    If not found, it attempts to download from configured URLs.
    If download fails or is not configured, it trains the model from scratch.
    """
    # 1. Attempt local load
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        try:
            return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)
        except Exception:
            pass

    # 2. Attempt download from release
    if MODEL_URL and VECTORIZER_URL:
        if download_file(MODEL_URL, MODEL_PATH) and download_file(VECTORIZER_URL, VECTORIZER_PATH):
            return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)

    # 3. Fallback to local training
    return train_model()

def predict_language(text, model, vectorizer):
    """
    Transforms input text using the trained vectorizer and predicts 
    the language label and probability distribution using the Naive Bayes model.
    """
    if not text or not text.strip():
        return None
    
    X = vectorizer.transform([text])
    
    # Get the predicted class (language code)
    prediction = model.predict(X)[0]
    
    # Get probability distribution
    probs = model.predict_proba(X)[0]
    classes = model.classes_
    
    # Create a sorted list of (language_name, probability)
    prob_dist = []
    for i, prob in enumerate(probs):
        lang_code = classes[i]
        lang_name = LANG_MAP.get(lang_code, lang_code)
        prob_dist.append((lang_name, float(prob)))
    
    # Sort by probability descending
    prob_dist.sort(key=lambda x: x[1], reverse=True)
    
    # Identify top contributing n-grams
    feature_names = vectorizer.get_feature_names_out()
    # Find which features (n-grams) are present in the input
    nonzero_indices = X.nonzero()[1]
    
    top_ngrams = []
    if len(nonzero_indices) > 0:
        # For simplicity, we'll look at the n-grams present in the input
        # and their counts in the current text
        for idx in nonzero_indices:
            ngram = feature_names[idx]
            count = X[0, idx]
            top_ngrams.append((ngram, int(count)))
        
        # Sort by frequency in the input
        top_ngrams.sort(key=lambda x: x[1], reverse=True)
    
    return {
        "prediction_code": prediction,
        "prediction_name": LANG_MAP.get(prediction, prediction),
        "probability_dist": prob_dist[:5],  # Top 5 candidates
        "detected_ngrams": top_ngrams[:10]   # Top 10 n-grams found
    }

if __name__ == "__main__":
    train_model()
