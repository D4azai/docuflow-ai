"""Local OCR and train-only text features for document classification."""
import re
import unicodedata

from PIL import ImageOps
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

OCR_VERSION = "tesseract-eng-psm3-gray-max2400-v1"
TEXT_VERSION = "word-char-tfidf-linear-svm-v1"


def clean_text(text):
    text = unicodedata.normalize("NFKC", text).lower()
    # Mask long numeric identifiers (including potential archive/Bates stamps).
    text = re.sub(r"\b\d{5,}\b", " longnumber ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_text(image):
    import pytesseract

    page = ImageOps.exif_transpose(image).convert("L")
    page.thumbnail((2400, 2400))
    return clean_text(pytesseract.image_to_string(
        page, lang="eng", config="--oem 1 --psm 3", timeout=90))


def make_text_model(c=1.0):
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                     max_features=30000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                     min_df=2, max_features=40000, sublinear_tf=True)),
        ])),
        ("classifier", LinearSVC(C=c, class_weight="balanced",
                                 dual="auto", max_iter=10000, random_state=42)),
    ])
