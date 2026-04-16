import json
import sys
from pathlib import Path

import joblib

from preprocess import preprocess_text


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"


def load_assets():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            "Trained model files are missing. Run 'python ml-model/train_model.py' first."
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def main():
    if len(sys.argv) < 2:
        raise ValueError("Input text is required as a command line argument.")

    input_text = " ".join(sys.argv[1:]).strip()
    if not input_text:
        raise ValueError("Input text cannot be empty.")

    model, vectorizer = load_assets()
    processed_text = preprocess_text(input_text)
    features = vectorizer.transform([processed_text])

    prediction_index = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    confidence = float(max(probabilities))

    label = "Real" if prediction_index == 1 else "Fake"
    result = {
        "prediction": label,
        "confidence": f"{confidence * 100:.2f}%"
    }

    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        sys.exit(1)
