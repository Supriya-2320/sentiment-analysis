from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from text_preprocessing import preprocess_text


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"
MODEL_PATH = BASE_DIR / "dataset_sentiment_model.joblib"
VECTORIZER_PATH = BASE_DIR / "dataset_tfidf_vectorizer.joblib"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["comment", "sentiment"])

    x = df["comment"].astype(str)
    y = df["sentiment"].astype(str)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_text,
                    lowercase=False,
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    random_state=42,
                    solver="liblinear",
                ),
            ),
        ]
    )

    min_class_count = y_train.value_counts().min()
    cv_splits = max(2, min(5, int(min_class_count)))

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__min_df": [1, 2],
            "tfidf__max_df": [0.85, 0.95, 1.0],
            "classifier__C": [1.0, 2.0, 5.0, 10.0],
            "classifier__class_weight": [None, "balanced"],
        },
        scoring="accuracy",
        cv=StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42),
        refit=True,
        n_jobs=1,
    )
    search.fit(x_train, y_train)
    model = search.best_estimator_

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    print("Sentiment Analysis Model Training")
    print(f"Dataset loaded from: {DATA_PATH}")
    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")
    print("Preprocessing: lowercase text and remove punctuation")
    print("Vectorizer: TF-IDF")
    print("Classifier: Logistic Regression")
    print(f"Cross-validation folds: {cv_splits}")
    print(f"Best Parameters: {search.best_params_}")
    print(f"Accuracy: {accuracy:.2%}")

    sample_comment = "Doctor explained the treatment very clearly"
    sample_prediction = model.predict([sample_comment])[0]

    print("\nSample Prediction")
    print(f"Comment: {sample_comment}")
    print(f"Predicted sentiment: {sample_prediction}")

    joblib.dump(model, MODEL_PATH)
    joblib.dump(model.named_steps["tfidf"], VECTORIZER_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Vectorizer saved to: {VECTORIZER_PATH}")


if __name__ == "__main__":
    main()
