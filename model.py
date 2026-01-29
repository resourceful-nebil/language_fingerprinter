import joblib
import os
import requests
from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Configuration
MODEL_PATH = "model.joblib"
VECTORIZER_PATH = "vectorizer.joblib"
DATASET_NAME = "papluca/language-identification"

# GitHub Release URLs (Replace these after uploading files to your GitHub Release)
MODEL_URL = "" 
VECTORIZER_URL = ""

# Language mapping for better UI display
LANG_MAP = {
    'ar': 'Arabic', 'bg': 'Bulgarian', 'de': 'German', 'el': 'Greek',
    'en': 'English', 'es': 'Spanish', 'fr': 'French', 'hi': 'Hindi',
    'it': 'Italian', 'ja': 'Japanese', 'nl': 'Dutch', 'pl': 'Polish',
    'pt': 'Portuguese', 'ru': 'Russian', 'sw': 'Swahili', 'th': 'Thai',
    'tr': 'Turkish', 'ur': 'Urdu', 'vi': 'Vietnamese', 'zh': 'Chinese'
}

def download_file(url, destination):
    """Download a file from a URL with a progress message."""
    if not url:
        return False
    try:
        print(f"Downloading {destination} from GitHub Release...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(destination, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Successfully downloaded {destination}")
        return True
    except Exception as e:
        print(f"Failed to download {destination}: {e}")
        return False

def train_model():
    """Load dataset, train model and vectorizer, and save them."""
    print("Loading dataset from Hugging Face...")
    dataset = load_dataset(DATASET_NAME)
    
    train_texts = dataset["train"]["text"]
    train_labels = dataset["train"]["labels"]
    
    print("Vectorizing text data (Character N-grams)...")
    vectorizer = CountVectorizer(analyzer="char", ngram_range=(2, 3))
    X_train = vectorizer.fit_transform(train_texts)
    y_train = train_labels
    
    print("Training Multinomial Naive Bayes classifier...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    # Save the model and vectorizer
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Model saved to {MODEL_PATH} and vectorizer to {VECTORIZER_PATH}")
    
    return model, vectorizer

def load_model():
    """Load model and vectorizer from disk, download from release, or train if missing."""
    # 1. Try to load local files
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            vectorizer = joblib.load(VECTORIZER_PATH)
            return model, vectorizer
        except:
            print("Local model files corrupted. Re-evaluating...")

    # 2. If not found locally, try to download from GitHub Release
    if MODEL_URL and VECTORIZER_URL:
        success_m = download_file(MODEL_URL, MODEL_PATH)
        success_v = download_file(VECTORIZER_URL, VECTORIZER_PATH)
        if success_m and success_v:
            return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)

    # 3. Fallback: Train locally
    print("Model files not found or download failed. Training from scratch...")
    return train_model()

def predict_language(text, model, vectorizer):
    """Predict the language of a given text."""
    if not text or not text.strip():
        return None
    
    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    
    return prediction, LANG_MAP.get(prediction, prediction)

if __name__ == "__main__":
    train_model()
