from pathlib import Path
import sys

import joblib


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sentiment_model.joblib"


def predict_sentiment(text: str) -> str:
    model = joblib.load(MODEL_PATH)
    prediction = model.predict([text])[0]
    return str(prediction)


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python predict.py "Enter your comment here"')
        return

    comment = " ".join(sys.argv[1:])
    sentiment = predict_sentiment(comment)
    print(f"Comment: {comment}")
    print(f"Predicted sentiment: {sentiment}")


if __name__ == "__main__":
    main()
