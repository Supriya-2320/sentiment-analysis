# Sentiment Analysis of Comments Received Through E-Consultation Module

This is a simple machine learning mini-project for classifying comments from an e-consultation system into `positive`, `negative`, and `neutral` sentiments.

## Features

- Trains a Logistic Regression sentiment model using TF-IDF features
- Preprocesses text by lowercasing it and removing punctuation
- Tunes Logistic Regression settings to improve accuracy
- Predicts sentiment for new comments
- Includes a Flask web interface for demo
- Shows the trained model accuracy in the web UI
- Uses a sample CSV dataset that you can extend

## Project Structure

```text
.
|-- app.py
|-- data/
|   `-- comments.csv
|-- predict.py
|-- README.md
|-- requirements.txt
|-- templates/
|   `-- index.html
`-- train_model.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python train_model.py
```

This will create or update:

```text
sentiment_model.joblib
```

It will also create an `outputs/` folder with:

- `metrics.txt`
- `sentiment_distribution.png`
- `confusion_matrix.png`

The web app reads `outputs/metrics.txt` and displays the latest model accuracy on the home page.

## Predict from Terminal

```bash
python predict.py "The portal is very helpful and easy to use"
```

## Run the Web App

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Output

- Input comment
- Predicted sentiment: `positive`, `negative`, or `neutral`
- Evaluation metrics saved in a text file
- Charts for dataset distribution and confusion matrix

## Suggested Future Improvements

- Use a larger real dataset
- Add graphs for sentiment distribution
- Store comments in a database
- Add user login/admin dashboard
