import re
import string

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


STEMMER = PorterStemmer()
STOP_WORDS = set(ENGLISH_STOP_WORDS)
PUNCTUATION_PATTERN = re.compile(f"[{re.escape(string.punctuation)}]")


def preprocess_text(text: str) -> str:
    """Clean text: lowercase, remove punctuation, remove extra spaces"""

    # ✅ Handle None / empty safely
    if not text:
        return ""

    # ✅ Convert to lowercase (IMPORTANT)
    text = str(text).lower()

    # ✅ Remove punctuation
    text = PUNCTUATION_PATTERN.sub(" ", text)

    # ✅ Remove numbers & special characters
    text = re.sub(r"[^a-z\s]", " ", text)

    # ✅ Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize_and_stem(text: str) -> list[str]:
    cleaned_text = preprocess_text(text)

    tokens = cleaned_text.split()

    return [
        STEMMER.stem(token)
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]