import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocess import preprocess_corpus


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR.parent / "dataset"
DEFAULT_DATASET = DATASET_DIR / "sample_news.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
METRICS_PATH = BASE_DIR / "metrics.json"


def load_dataset(dataset_path: Path) -> list[dict[str, str]]:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Add a CSV with 'text' and 'label' columns."
        )

    with dataset_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or not {"text", "label"}.issubset(reader.fieldnames):
            raise ValueError("Dataset must contain 'text' and 'label' columns.")

        rows = []
        for row in reader:
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()
            if text and label in {"fake", "real"}:
                rows.append({"text": text, "label": label})

    if len(rows) < 4:
        raise ValueError("Dataset must contain at least 4 labeled rows.")

    return rows


def main():
    dataset_path = DEFAULT_DATASET
    rows = load_dataset(dataset_path)

    processed_text = preprocess_corpus([row["text"] for row in rows])
    labels = [1 if row["label"] == "real" else 0 for row in rows]

    x_train, x_test, y_train, y_test = train_test_split(
        processed_text,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels
    )

    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 3),
        sublinear_tf=True,
        min_df=1,
        max_df=0.95
    )
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    model = LogisticRegression(
        max_iter=2000,
        solver="liblinear",
        C=4.0,
        class_weight="balanced"
    )
    model.fit(x_train_tfidf, y_train)

    predictions = model.predict(x_test_tfidf)
    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", zero_division=0
    )

    cv_pipeline = Pipeline(
        steps=[
            (
                "vectorizer",
                TfidfVectorizer(
                    max_features=8000,
                    ngram_range=(1, 3),
                    sublinear_tf=True,
                    min_df=1,
                    max_df=0.95
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    solver="liblinear",
                    C=4.0,
                    class_weight="balanced"
                ),
            ),
        ]
    )

    metrics = {
        "dataset": str(dataset_path),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1_score), 4),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["fake", "real"],
            output_dict=True,
            zero_division=0
        ),
        "cross_validation_accuracy": round(
            float(
                np.mean(
                    cross_val_score(
                        cv_pipeline,
                        processed_text,
                        labels,
                        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                        scoring="accuracy"
                    )
                )
            ),
            4
        )
    }

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Model training complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
