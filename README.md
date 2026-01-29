# 🌍 Language Fingerprinter

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://language-fingerprinter.streamlit.app/)

A machine learning application that identifies the language of a text input using **Character N-grams** and **Linguistic Fingerprinting**. This project demonstrates how character-level statistical patterns can be used for robust language identification.

## 🖼️ Preview

![Language Fingerprinter Detection](screenshot1.png)
_Detecting Arabic text and identifying linguistic patterns._

![Language Fingerprinter Analytics](screenshot2.png)
_Detailed confidence scores and character distribution analysis._

## 🚀 Overview

**Live Demo:** [language-fingerprinter.streamlit.app](https://language-fingerprinter.streamlit.app/)

Traditional language detection often relies on word dictionaries, which can fail with short texts, misspellings, or slang. The **Language Fingerprinter** takes a different approach by analyzing the "morphological fingerprint" of a language—the unique sequences of characters that appear most frequently.

By counting character bigrams and trigrams (sequences of 2 and 3 letters), the model can accurately distinguish between languages even when they share similar alphabets or roots.

## 🧠 Methodology

### 1. Character N-grams

The input text is broken down into overlapping sequences of characters:

- **Bigrams (n=2):** "hello" → `he`, `el`, `ll`, `lo`
- **Trigrams (n=3):** "hello" → `hel`, `ell`, `llo`

These patterns capture the statistical essence of a language (e.g., the prevalence of 'th' in English vs. 'sch' in German).

### 2. Feature Extraction

Using `CountVectorizer` from `scikit-learn`, the text is converted into a high-dimensional vector of n-gram frequencies. This creates a unique numerical profile for each input.

### 3. Classification

A **Multinomial Naive Bayes** classifier is trained on these frequency vectors. It calculates the probability of a text belonging to a specific language based on the distribution of its character patterns. Naive Bayes is particularly effective for this task as it handles high-dimensional frequency data with high efficiency.

## 📊 Dataset

The model is trained on the [papluca/language-identification](https://huggingface.co/datasets/papluca/language-identification) dataset from Hugging Face. It contains labeled sentences across **20 languages**, including:

- Arabic, Bulgarian, German, Greek, English, Spanish, French, Hindi, Italian, Japanese, Dutch, Polish, Portuguese, Russian, Swahili, Thai, Turkish, Urdu, Vietnamese, and Chinese.

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.8+
- [Python Launcher for Windows](https://docs.python.org/3/using/windows.html#launcher) (recommended for Windows users)

### Step 1: Clone the Repository

```bash
git clone <your-repo-url>
cd language_fingerprinter
```

### Step 2: Install Dependencies

```powershell
py -m pip install -r requirements.txt
```

### Step 3: Run the Application

```powershell
py -m streamlit run app.py
```

## 📁 Project Structure

- `app.py`: Streamlit-based user interface and application logic.
- `model.py`: Core machine learning logic (data loading, preprocessing, training, and prediction).
- `requirements.txt`: Python package dependencies.
- `.gitignore`: Configured to exclude large model binaries and temporary files.

## ⚙️ Model Management

The trained model (`model.joblib`) exceeds 100MB and is excluded from the Git repository.

- **Auto-Training:** On the first run, the application will automatically download the dataset from Hugging Face and train the model locally.
- **GitHub Releases:** For production or shared environments, pre-trained model binaries can be uploaded to GitHub Releases and linked in `model.py` for automatic downloading.

## 📝 License

This project is open-source and available under the MIT License.
