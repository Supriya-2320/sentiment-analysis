from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from text_preprocessing import preprocess_text


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "comments.csv"
MODEL_PATH = BASE_DIR / "sentiment_model.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["comment", "sentiment"])
    df["comment"] = df["comment"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    return df


def build_pipeline() -> Pipeline:
    tfidf_features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_text,
                    lowercase=False,
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_text,
                    lowercase=False,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("tfidf", tfidf_features),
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


def build_param_grid() -> dict:
    return {
        "tfidf__word_tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__word_tfidf__min_df": [1, 2],
        "tfidf__word_tfidf__max_df": [0.85, 0.95, 1.0],
        "classifier__C": [1.0, 2.0, 5.0, 10.0],
        "classifier__class_weight": [None, "balanced"],
    }


def evaluate_model(model: Pipeline, x_test: pd.Series, y_test: pd.Series) -> dict:
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )
    report = classification_report(y_test, predictions, zero_division=0)
    return {
        "predictions": predictions,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report": report,
    }


def tune_logistic_regression(
    x_train: pd.Series, y_train: pd.Series, x_test: pd.Series, y_test: pd.Series
):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=build_param_grid(),
        scoring="accuracy",
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    search.fit(x_train, y_train)
    metrics = evaluate_model(search.best_estimator_, x_test, y_test)
    return {
        "name": "Logistic Regression",
        "search": search,
        "metrics": metrics,
        "cv_score": search.best_score_,
    }


def save_class_distribution(df: pd.DataFrame) -> None:
    counts = df["sentiment"].value_counts().sort_index()

    plt.figure(figsize=(7, 5))
    counts.plot(kind="bar", color=["#b45309", "#6b7280", "#0f766e"])
    plt.title("Sentiment Distribution in Dataset")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Comments")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sentiment_distribution.png")
    plt.close()


def save_confusion_matrix(
    model: Pipeline, x_test: pd.Series, y_test: pd.Series
) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_estimator(
        model,
        x_test,
        y_test,
        cmap="Oranges",
        ax=ax,
    )
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png")
    plt.close(fig)


def build_summary_lines(result: dict) -> list[str]:
    metrics = result["metrics"]
    return [
        "Training Pipeline:",
        "- Preprocessing: lowercase text and remove punctuation",
        "- Vectorizer: TF-IDF word features + TF-IDF character n-grams",
        "- Classifier: Logistic Regression",
        (
            "- Tuned Logistic Regression: "
            f"Accuracy={metrics['accuracy']:.2%}, "
            f"Precision={metrics['precision']:.2%}, "
            f"Recall={metrics['recall']:.2%}, "
            f"F1={metrics['f1']:.2%}, "
            f"CV Accuracy={result['cv_score']:.2%}"
        )
    ]


def main() -> None:
    df = load_data()
    OUTPUT_DIR.mkdir(exist_ok=True)

    x_train, x_test, y_train, y_test = train_test_split(
        df["comment"],
        df["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"],
    )

    best_result = tune_logistic_regression(x_train, y_train, x_test, y_test)
    best_model = best_result["search"].best_estimator_
    best_metrics = best_result["metrics"]

    print("Model training completed.")
    print("\nTraining Pipeline:")
    print("Preprocessing: lowercase text and remove punctuation")
    print("Vectorizer: TF-IDF word features + TF-IDF character n-grams")
    print("Classifier: Logistic Regression")

    print("\nBest Model Result:")
    print(f"Best Model: {best_result['name']}")
    print(f"Best Parameters: {best_result['search'].best_params_}")
    print(f"Accuracy: {best_metrics['accuracy']:.2%}")
    print(f"Precision: {best_metrics['precision']:.2%}")
    print(f"Recall: {best_metrics['recall']:.2%}")
    print(f"F1-Score: {best_metrics['f1']:.2%}")
    print("\nClassification Report:")
    print(best_metrics["report"])

    joblib.dump(best_model, MODEL_PATH)
    print(f"Best model saved to: {MODEL_PATH}")

    save_class_distribution(df)
    save_confusion_matrix(best_model, x_test, y_test)

    metrics_path = OUTPUT_DIR / "metrics.txt"
    metrics_path.write_text(
        "\n".join(
            [
                "Sentiment Analysis Evaluation",
                "",
                *build_summary_lines(best_result),
                "",
                "Best Model Result:",
                f"Best Model: {best_result['name']}",
                f"Best Parameters: {best_result['search'].best_params_}",
                f"Accuracy: {best_metrics['accuracy']:.2%}",
                f"Precision: {best_metrics['precision']:.2%}",
                f"Recall: {best_metrics['recall']:.2%}",
                f"F1-Score: {best_metrics['f1']:.2%}",
                "",
                "Classification Report:",
                best_metrics["report"],
            ]
        ),
        encoding="utf-8",
    )
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved chart to: {OUTPUT_DIR / 'sentiment_distribution.png'}")
    print(f"Saved chart to: {OUTPUT_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
