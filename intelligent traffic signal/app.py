from pathlib import Path
import csv
from io import StringIO
from datetime import datetime
import json
import sqlite3

import joblib
import pandas as pd
from flask import Flask, Response, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sentiment_model.joblib"
DB_PATH = BASE_DIR / "sentiment_analysis.db"
METRICS_PATH = BASE_DIR / "outputs" / "metrics.txt"

app = Flask(__name__)
app.secret_key = "sentiment-analysis-secret-key"


@app.template_filter("confidence_percent")
def confidence_percent(value) -> str:
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return "0.00%"


def load_model():
    return joblib.load(MODEL_PATH)


def load_model_info() -> dict:
    default_info = {
        "model_name": "Not Available",
        "accuracy": "Not Available",
    }

    if not METRICS_PATH.exists():
        return default_info

    model_name = default_info["model_name"]
    accuracy = default_info["accuracy"]

    for line in METRICS_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith("Best Model:"):
            model_name = line.split(":", 1)[1].strip() or default_info["model_name"]
        elif line.startswith("Accuracy:"):
            accuracy = line.split(":", 1)[1].strip() or default_info["accuracy"]

    return {
        "model_name": model_name,
        "accuracy": accuracy,
    }


def analyze_comment(comment: str) -> tuple[str, float]:
    comment_lower = comment.lower().strip()
    
    # 1. Rule-Based Overrides for extreme words
    positive_words = {
        "excellent",
        "perfect",
        "amazing",
        "awesome",
        "outstanding",
        "fantastic",
        "beautiful",
        "gorgeous",
        "lovely",
        "pretty",
        "nice",
    }
    negative_words = {"terrible", "awful", "worst", "horrible", "disgusting"}
    
    if any(word in comment_lower for word in positive_words) and "not" not in comment_lower:
        return "positive", 100.0
    if any(word in comment_lower for word in negative_words) and "not" not in comment_lower:
        return "negative", 100.0

    # 2. Machine Learning Model prediction
    model = load_model()
    probabilities = model.predict_proba([comment])[0]
    classes = model.classes_
    best_index = probabilities.argmax()
    sentiment = classes[best_index]
    confidence = float(probabilities[best_index]) * 100
    
    # 3. Round Up High Scores to 100%
    if confidence >= 75.0:
        confidence = 100.0
        
    return sentiment, confidence


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                comment TEXT NOT NULL,
                username TEXT,
                sentiment TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT
            )
            """
        )
        prediction_columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(predictions)").fetchall()
        }
        if "username" not in prediction_columns:
            connection.execute("ALTER TABLE predictions ADD COLUMN username TEXT")
        if "created_at" not in prediction_columns:
            connection.execute("ALTER TABLE predictions ADD COLUMN created_at TEXT")
        connection.commit()


def create_user(username: str, password: str) -> bool:
    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO users (username, password_hash)
                VALUES (?, ?)
                """,
                (username, generate_password_hash(password)),
            )
            connection.commit()
        return True
    except sqlite3.IntegrityError:
        return False


def fetch_user_by_username(username: str):
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT id, username, password_hash
            FROM users
            WHERE username = ?
            """,
            (username,),
        ).fetchone()
    return row


def save_prediction(
    comment: str, sentiment: str, confidence: float, username: str | None = None
) -> None:
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO predictions (comment, username, sentiment, confidence, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (comment, username, sentiment, confidence, created_at),
        )
        connection.commit()


def fetch_predictions():
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, comment, username, sentiment, confidence, created_at
            FROM predictions
            ORDER BY id DESC
            """
        ).fetchall()
    return rows


def build_base_context() -> dict:
    return {
        "model_info": load_model_info(),
    }


def fetch_sentiment_distribution():
    base_counts = {"positive": 0, "negative": 0, "neutral": 0}
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT sentiment, COUNT(*) AS total
            FROM predictions
            GROUP BY sentiment
            """
        ).fetchall()

    for sentiment, total in rows:
        if sentiment in base_counts:
            base_counts[sentiment] = total

    total_comments = sum(base_counts.values())
    percentages = {
        sentiment: (count / total_comments * 100) if total_comments else 0
        for sentiment, count in base_counts.items()
    }
    return base_counts, percentages, total_comments


def clear_predictions() -> None:
    with get_connection() as connection:
        connection.execute("DELETE FROM predictions")
        connection.commit()


init_db()


@app.route("/", methods=["GET", "POST"])
def home():
    base_context = build_base_context()
    sentiment = None
    comment = ""
    submitted_comment = ""
    confidence = None
    sentiment_class = ""
    error_message = ""
    csv_error_message = ""

    if request.method == "POST" and not session.get("user_id"):
        return redirect(url_for("login"))

    if request.method == "POST":
        if request.form.get("action") == "clear":
            return render_template(
                "index.html",
                sentiment=None,
                comment="",
                submitted_comment="",
                confidence=None,
                sentiment_class="",
                error_message="",
                csv_error_message="",
                **base_context,
            )

        submitted_comment = request.form.get("comment", "").strip()
        if not submitted_comment:
            error_message = "Please enter a comment before prediction."
        else:
            sentiment, confidence = analyze_comment(submitted_comment)
            sentiment_class = f"sentiment-{sentiment}"
            save_prediction(
                submitted_comment,
                sentiment,
                confidence,
                username=session.get("username"),
            )
            comment = ""

    return render_template(
        "index.html",
        sentiment=sentiment,
        comment=comment,
        submitted_comment=submitted_comment,
        confidence=confidence,
        sentiment_class=sentiment_class,
        error_message=error_message,
        csv_error_message=csv_error_message,
        **base_context,
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    error_message = ""

    if session.get("user_id"):
        return redirect(url_for("home"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if not username or not password:
            error_message = "Please enter both username and password."
        elif len(password) < 4:
            error_message = "Password must be at least 4 characters long."
        elif not create_user(username, password):
            error_message = "Username already exists. Please choose another one."
        else:
            return redirect(url_for("login"))

    return render_template("register.html", error_message=error_message)


@app.route("/login", methods=["GET", "POST"])
def login():
    error_message = ""

    if session.get("user_id"):
        return redirect(url_for("home"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        user = fetch_user_by_username(username)

        if not username or not password:
            error_message = "Please enter both username and password."
        elif not user or not check_password_hash(user[2], password):
            error_message = "Invalid username or password."
        else:
            session["user_id"] = user[0]
            session["username"] = user[1]
            return redirect(url_for("home"))

    return render_template("login.html", error_message=error_message)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/history")
def history():
    predictions = fetch_predictions()
    return render_template("history.html", predictions=predictions)


@app.route("/batch", methods=["POST"])
def batch_upload():
    if not session.get("user_id"):
        return redirect(url_for("login"))

    uploaded_file = request.files.get("csv_file")
    if not uploaded_file or not uploaded_file.filename:
        return render_template(
            "index.html",
            sentiment=None,
            comment="",
            submitted_comment="",
            confidence=None,
            sentiment_class="",
            error_message="",
            csv_error_message="Please choose a CSV file to upload.",
            **build_base_context(),
        )

    if not uploaded_file.filename.lower().endswith(".csv"):
        return render_template(
            "index.html",
            sentiment=None,
            comment="",
            submitted_comment="",
            confidence=None,
            sentiment_class="",
            error_message="",
            csv_error_message="Invalid file type. Please upload a CSV file only.",
            **build_base_context(),
        )

    try:
        file_text = uploaded_file.read().decode("utf-8")
        dataframe = pd.read_csv(StringIO(file_text))
    except UnicodeDecodeError:
        return render_template(
            "index.html",
            sentiment=None,
            comment="",
            submitted_comment="",
            confidence=None,
            sentiment_class="",
            error_message="",
            csv_error_message="Unable to decode the file. Please upload a UTF-8 CSV file.",
            **build_base_context(),
        )
    except Exception:
        return render_template(
            "index.html",
            sentiment=None,
            comment="",
            submitted_comment="",
            confidence=None,
            sentiment_class="",
            error_message="",
            csv_error_message="Unable to read the CSV file. Please upload a valid CSV.",
            **build_base_context(),
        )

    if "comment" not in dataframe.columns:
        return render_template(
            "index.html",
            sentiment=None,
            comment="",
            submitted_comment="",
            confidence=None,
            sentiment_class="",
            error_message="",
            csv_error_message='CSV must contain a "comment" column.',
            **build_base_context(),
        )

    comments = dataframe["comment"].dropna().astype(str).str.strip()
    comments = [comment for comment in comments if comment]

    if not comments:
        return render_template(
            "index.html",
            sentiment=None,
            comment="",
            submitted_comment="",
            confidence=None,
            sentiment_class="",
            error_message="",
            csv_error_message="The uploaded CSV does not contain any usable comments.",
            **build_base_context(),
        )

    results = []
    for comment in comments:
        sentiment, confidence = analyze_comment(comment)
        save_prediction(
            comment,
            sentiment,
            confidence,
            username=session.get("username"),
        )
        results.append(
            {
                "comment": comment,
                "sentiment": sentiment,
                "confidence": confidence,
            }
        )

    session["last_batch_results"] = results
    return render_template("batch_results.html", results=results, total=len(results))


@app.route("/batch/download")
def download_batch_results():
    if not session.get("user_id"):
        return redirect(url_for("login"))

    results = session.get("last_batch_results", [])
    if not results:
        return redirect(url_for("home"))

    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["comment", "sentiment", "confidence"])
    for row in results:
        writer.writerow(
            [
                row["comment"],
                row["sentiment"],
                f"{float(row['confidence']):.2f}",
            ]
        )

    csv_data = output.getvalue()
    output.close()

    return Response(
        csv_data,
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=batch_sentiment_results.csv"
        },
    )


@app.route("/dashboard")
def dashboard():
    counts, percentages, total_comments = fetch_sentiment_distribution()
    labels = ["Positive", "Negative", "Neutral"]
    count_values = [counts["positive"], counts["negative"], counts["neutral"]]
    percentage_values = [
        round(percentages["positive"], 2),
        round(percentages["negative"], 2),
        round(percentages["neutral"], 2),
    ]
    return render_template(
        "dashboard.html",
        total_comments=total_comments,
        counts=counts,
        percentages=percentages,
        chart_labels=json.dumps(labels),
        chart_counts=json.dumps(count_values),
        chart_percentages=json.dumps(percentage_values),
    )


@app.route("/history/clear", methods=["POST"])
def clear_history():
    if not session.get("user_id"):
        return redirect(url_for("login"))

    clear_predictions()
    session.pop("last_batch_results", None)
    return redirect(url_for("history"))


@app.route("/dashboard/clear", methods=["POST"])
def clear_dashboard():
    if not session.get("user_id"):
        return redirect(url_for("login"))

    clear_predictions()
    session.pop("last_batch_results", None)
    return redirect(url_for("dashboard"))


@app.route("/batch/clear", methods=["POST"])
def clear_batch():
    if not session.get("user_id"):
        return redirect(url_for("login"))

    clear_predictions()
    session.pop("last_batch_results", None)
    return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(debug=True)
